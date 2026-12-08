# Общее ТЗ и план проекта: Система мониторинга повреждений застройки и изменений ландшафта

Координатор: `@Z0rko32`  
Репозиторий: https://github.com/Z0rko32/sat-change-monitor  
Ориентир защиты: **15–18 декабря 2026**  
Внутренний дедлайн сборки и проверки: **14 декабря 2026**

---

## 1. Что делаем (и что НЕ входит)

Делаем прикладной сквозной прототип мониторинга последствий ЧС по разновременным спутниковым снимкам («до / после») в **двух режимах**:

1. **`buildings` (основной сценарий — CV change detection):**
   * Датасет: срез `blanchon/LEVIR_CDPlus` (Hugging Face: 1 train-шард + 1 test-шард, ~970 МБ → тайлы `256×256`, `GSD = 0.5 м/px`, локальная UTM-привязка `EPSG:32614`).
   * Модель: `U-Net` (`segmentation-models-pytorch`, 6 каналов `[before_RGB, after_RGB]`), трекинг в MLflow, подбор порога на `val`, галерея ошибок FP/FN.
2. **`landscape` (дополнительный сценарий — мультиспектр Sentinel-2 и индексы):**
   * Датасет: `neet1797/burn2scar` v5.0 (`sample.zip`, 215.7 МБ, 200 тайлов `256×256`, 10 м GSD) + **2 реальные пары GeoTIFF «до / после»** из Copernicus Browser (каналы `B02, B03, B04, B08, B11, B12, SCL`).
   * Аналитика: спектральные индексы `NDVI`, `NBR`, `dNBR`, `NDBI`, маскирование облачности (`SCL` / `cloud_pct`), фильтрация сезонного шума, векторизация в GeoJSON (`EPSG:4326`), расчёт площадей в локальной UTM-проекции (`м²` / `га`).

**Что НЕ входит (чтобы не раздувать сроки):**
* Не качаем полные датасеты на десятки гигабайт — работаем на зафиксированных срезах (~1.25 ГБ).
* Не обучаем отдельную тяжёлую нейросеть для режима `landscape` — там работает спектральный детектор `dNBR/dNDVI` + фильтр облаков и сезонности.
* Не поднимаем Kubernetes, облачные хранилища DVC remote или авторизацию в FastAPI.

---

## 2. Команда, роли, ветки и ревью

| Участник | GitHub | Ветка | Зона ответственности | Основной ревьюер PR |
| :--- | :--- | :--- | :--- | :--- |
| **Славик** | `@GlooshSl` | `feat/data-tiling` | Загрузка срезов, тайлинг `256×256`, облачность `cloud_pct`, DVC (`fetch`/`tile`), `manifest.csv` | `@kerty0` |
| **Гриша** | `@kerty0` | `feat/geo-split` | Стандарт GeoTIFF (`CRS/GSD`), блочный сплит без spatial leakage (`drop`-буфер), `split.csv`, `test_no_leakage.py` | `@Z0rko32` |
| **Радион** | `@Z0rko32` | `feat/cv-model` | Обучение `U-Net`, MLflow, подбор порога, галерея ошибок FP/FN, `src/model/infer.py`, `models/config.json` | `@Vikabh` |
| **Вика** | `@Vikabh` | `feat/geo-analytics` | `NDVI/NBR/dNBR/NDBI`, фильтр облаков/сезонности, морфология, GeoJSON (`EPSG:4326`), площади UTM, `report.json` | `@kucheranton200` |
| **Антон** | `@kucheranton200` | `feat/api-demo` | FastAPI (`/health`, `/cases`, `/analyze`), тайловый инференс, Leaflet-карта, демо-кейсы, `Dockerfile` + `docker-compose.yml` | `@GlooshSl` |

---

## 3. Договорённости по интерфейсам (чтобы работать параллельно)

Все общие схемы и валидаторы зафиксированы в `src/contracts.py`. **Менять `src/contracts.py` без согласования с командой нельзя.**

| Стадия / Модуль | Владелец | Вход | Выход | Команда / точка входа |
| :--- | :--- | :--- | :--- | :--- |
| **1. Данные и тайлинг** | `@GlooshSl` | HF `LEVIR_CDPlus`, Zenodo `burn2scar/sample.zip`, 2 пары Copernicus | `data/processed/tiles/*.tif`, `data/processed/manifest.csv`, `dvc.yaml` | `python -m src.data.fetch` → `python -m src.data.tiling` (или `dvc repro`) |
| **2. Геопривязка и сплит** | `@kerty0` | `data/processed/manifest.csv` | `data/splits/split.csv`, `reports/split_report.json`, `tests/test_no_leakage.py` | `python -m src.geo.split --manifest data/processed/manifest.csv` |
| **3. Модель CV** | `@Z0rko32` | `manifest.csv`, `split.csv`, тайлы GeoTIFF | `models/best.pt`, `models/config.json`, `mlruns/`, `reports/error_gallery.png` | `python -m src.model.train` / `predict_tile(before, after, mode, config)` |
| **4. Геоаналитика** | `@Vikabh` | `before.tif`, `after.tif`, `prob_mask` `(H, W)` float32 `[0..1]` | `(geojson_dict, ChangeReport)` + `report.json` | `analyze_change(before_tif, after_tif, prob_mask, case_id, mode, threshold)` |
| **5. Сервис и демо** | `@kucheranton200` | `models/config.json`, `src/model/infer.py`, `src/analytics/pipeline.py`, демо-кейсы | Веб-карта `/` + API `/health`, `/cases`, `/analyze`, Docker-контейнер | `uvicorn src.api.app:app --port 8000` / `docker compose up --build` |

### Единые правила формата данных
1. **Растры:** только **GeoTIFF (`.tif`)** в формате каналов **`CHW`** (`rasterio`).
   * `buildings`: 3 канала `uint8` (`RGB`), `GSD = 0.5 м/px`, `CRS = EPSG:32614`.
   * `landscape`: 6 каналов `uint16` в порядке `[B02, B03, B04, B08, B11, B12]` (Sentinel-2), родной `CRS` и `GSD = 10 м/px`.
2. **Тайлы для разработки без ожидания соседей:** запускайте `python -m tests.fixtures.generate_fixtures` — скрипт создаёт 6 валидных GeoTIFF 64×64 (`buildings` + `landscape`) и `tests/fixtures/generated/manifest.csv`. Все модули обязаны проходить `pytest -v` на этих фикстурах.
3. **Крупные файлы:** `data/raw/`, `data/processed/`, `models/*.pt`, `mlruns/` не коммитятся в Git (см. `.gitignore`).

---

## 4. График работы и порядок слияния PR

| Даты | Этап | Что должно быть готово |
| :--- | :--- | :--- |
| **8 дек (вт)** | Старт | Все склонировали репо, создали свои ветки, проверили `pytest -v`. `@kucheranton200` принял инвайт в Collaborators. |
| **9–11 дек (ср–пт)** | Разработка в 5 ветках | Каждый закрывает свой Issue (`#1`–`#5`) и открывает Pull Request в `main` с зелёным CI. |
| **12 дек (сб)** | Интеграция | Ревью и мёрж всех 5 PR в `main`. Порядок мёржа: **#1 (`feat/data-tiling`) → #2 (`feat/geo-split`) → #3 (`feat/cv-model`) и #4 (`feat/geo-analytics`) → #5 (`feat/api-demo`)**. |
| **13 дек (вс)** | Docker и демо | Сборка `docker compose up --build`, проверка 2–3 предзагруженных демо-кейсов на карте без зависимости от сети. |
| **14 дек (пн)** | Подготовка к защите | Графики MLflow, паспорт сплита и галерея ошибок в презентацию, короткий прогон выступления (2–3 мин на человека). |

---

## 5. Правила работы с Git и PR

1. Прямой пуш в `main` закрыт. Работаем только в своей ветке (`feat/...`).
2. Перед открытием PR обязательно прогнать локально:
   ```bash
   pytest -v
   ```
3. В описании PR указать `Closes #<номер-issue>` и кратко перечислить, что сделано и как проверено.
4. Для мёржа нужны: зелёный `CI / test` и **1 апрув** от ревьюера. Используем **Squash and merge**.
