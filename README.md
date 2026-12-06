# Система мониторинга повреждений застройки и изменений ландшафта по разновременным спутниковым снимкам

Прикладная система анализа разновременных спутниковых снимков («до / после») для мониторинга последствий ЧС: выявления повреждений/изменений застройки и гарей/деградации растительности с экспортом полигонов в **GeoJSON**, расчётом площадей в метрической UTM-проекции и интерактивной картой на базе **FastAPI + Docker + Leaflet**.

---

## Архитектура: два режима анализа

Оба режима работают через единый GeoTIFF-контракт (`src/contracts.py`), общий модуль геоаналитики и единое API:

1. **`buildings` (основной сценарий — CV change detection «до / после»)**
   * **Данные:** срез `blanchon/LEVIR_CDPlus` (Hugging Face: 1 train + 1 test parquet-шард, ~970 МБ → тайлы `256×256`, `GSD = 0.5 м/px`, локальная метрическая привязка `EPSG:32614`).
   * **Модель:** `U-Net` (`segmentation-models-pytorch`, 6 каналов `[before_RGB, after_RGB]`) с трекингом в MLflow и подбором порога на валидации.
   * **Выход:** бинарная маска изменений → полигоны GeoJSON (`EPSG:4326`) → площадь в `м²` и `га`.

2. **`landscape` (дополнительный сценарий — мультиспектр Sentinel-2 и индексы)**
   * **Данные:** `neet1797/burn2scar` (`sample.zip`, 215.7 МБ, 200 тайлов Sentinel-2, `GSD = 10 м/px`) + 2 реальные пары GeoTIFF «до / после» из Copernicus Browser (каналы `B02, B03, B04, B08, B11, B12, SCL`).
   * **Аналитика:** расчёт `NDVI`, `NBR`, `dNBR`, `NDBI`, маскирование облачности (`SCL` / `cloud_pct`), фильтрация сезонных ложных срабатываний, векторизация в GeoJSON и расчёт площадей в локальной UTM-проекции.

---

## Команда, роли и ветки

Работа ведётся строго через Pull Request в ветку `main`. Перед слиянием автоматически запускается CI (`pytest`).

| Участник | Ветка | Зона ответственности |
| :--- | :--- | :--- |
| **Радион** | `feat/cv-model` | Обучение `U-Net`, трекинг экспериментов в MLflow, подбор порога, разбор ошибок FP/FN, модуль инференса (`src/model/`) |
| **Вика** | `feat/geo-analytics` | Индексы `NDVI/NBR/dNBR/NDBI`, фильтрация сезонного шума и облаков, векторизация в GeoJSON, расчёт площадей в UTM, `report.json` (`src/analytics/`) |
| **Славик** | `feat/data-tiling` | Скачивание срезов датасетов, тайлинг `256×256` с перекрытием, расчёт облачности `cloud_pct`, DVC-стадии `fetch`/`tile`, `manifest.csv` (`src/data/`) |
| **Гриша** | `feat/geo-split` | Единый стандарт GeoTIFF (`CRS/GSD`), блочный сплит без spatial leakage с буфером `drop`, `split.csv`, автотест `test_no_leakage.py` (`src/geo/`) |
| **Антон** | `feat/api-demo` | FastAPI (`/health`, `/cases`, `/analyze`), Leaflet-карта «до / после» + слой GeoJSON, предзагруженные демо-кейсы, `Dockerfile` + `docker-compose.yml` (`src/api/`) |

---

## Структура репозитория

```text
sat-change-monitor/
├── .github/workflows/ci.yml      # Автопрогон pytest на каждый PR в main
├── src/
│   ├── contracts.py              # Единые Pydantic-схемы и валидаторы (manifest, split, config, report)
│   ├── data/tiling.py            # Загрузка, тайлинг с перекрытием, облачность
│   ├── geo/split.py              # Проверка CRS/GSD, блочный сплит, аудит утечек
│   ├── model/infer.py            # Конфиг модели и инференс (сейчас dummy_predict)
│   ├── analytics/pipeline.py     # Индексы NDVI/NBR/dNBR/NDBI, векторизация GeoJSON, площади UTM
│   └── api/app.py                # FastAPI-сервис (/health, /cases, /analyze)
├── tests/
│   ├── fixtures/generate_fixtures.py  # Генератор синтетических GeoTIFF 64x64 (UTM)
│   └── test_smoke.py                  # Сквозной smoke-тест пайплайна и API
├── PROGRESS.md                   # План на 4 рывка и чек-лист команды
└── requirements.txt              # Базовые зависимости без конфликтов
```

---

## Быстрый старт

```bash
python -m venv .venv
# Windows PowerShell:
.\.venv\Scripts\Activate.ps1
# Linux / macOS:
# source .venv/bin/activate

pip install -r requirements.txt
pytest -v
```

Запуск локального API-сервера (на заглушке):

```bash
uvicorn src.api.app:app --reload
```

> Тяжёлые ML/MLOps-пакеты (`torch`, `segmentation-models-pytorch`, `mlflow`, `dvc`, `datasets`) ставятся отдельно в ветках `feat/cv-model` и `feat/data-tiling`, чтобы базовый CI оставался быстрым.
