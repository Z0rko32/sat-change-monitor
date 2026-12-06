# План работы и прогресс проекта (7–14 декабря)

Ориентировочная дата защиты: **15–18 декабря**.

---

## 4 рывка до защиты

### Рывок 1 — Стартовый каркас и контракты (7 декабря)
- [x] Инициализировать репозиторий `sat-change-monitor` с веткой `main` и защитой PR
- [x] Зафиксировать единые контракты (`src/contracts.py`): `manifest.csv`, `split.csv`, `models/config.json`, `report.json`
- [x] Поднять заглушки всех 5 модулей + генератор синтетических GeoTIFF 64×64 (`tests/fixtures/`)
- [x] Настроить `pytest` smoke-тест и GitHub Actions CI

### Рывок 2 — Базовые модули в 5 ветках (8–11 декабря)
- [ ] **Славик (`feat/data-tiling`)**:
  - [ ] Скрипт скачивания среза `blanchon/LEVIR_CDPlus` (1 train + 1 test shard) и `burn2scar/sample.zip` + 2 пары Copernicus GeoTIFF
  - [ ] Тайлинг `256×256` с перекрытием + расчёт `cloud_pct` и фильтрация облачных тайлов
  - [ ] DVC-стадии `fetch`, `tile` (`dvc.yaml`) и валидный `data/processed/manifest.csv`
- [ ] **Гриша (`feat/geo-split`)**:
  - [ ] Приведение растров к единому стандарту GeoTIFF (`CRS/GSD`)
  - [ ] Блочный сплит без пространственных утечек (`StratifiedGroupKFold` + буфер `drop`) → `data/splits/split.csv`
  - [ ] Автотест `tests/test_no_leakage.py` и паспорт сплита `split_report.json`
- [ ] **Радион (`feat/cv-model`)**:
  - [ ] Обучение `U-Net` (`segmentation-models-pytorch`, 6 каналов `[before, after]`) на срезе `buildings`
  - [ ] Логирование в MLflow (IoU, F1, Precision, Recall) + подбор оптимального порога на `val`
  - [ ] Экспорт `models/best.pt` + `models/config.json`, реальный `predict_tile()` в `src/model/infer.py` и галерея ошибок FP/FN
- [ ] **Вика (`feat/geo-analytics`)**:
  - [ ] Спектральные индексы `NDVI`, `NBR`, `dNBR`, `NDBI` + фильтрация облаков и сезонных ложных срабатываний
  - [ ] Морфологическая очистка маски, векторизация в GeoJSON (`EPSG:4326`), расчёт площадей в локальной UTM (`м²`/`га`) и `report.json`
- [ ] **Антон (`feat/api-demo`)**:
  - [ ] FastAPI (`/health`, `/cases`, `/analyze`) с тайловым инференсом на целой сцене
  - [ ] Интерактивная карта Leaflet (слои «до / после» + полигоны GeoJSON + сводка площадей)
  - [ ] 2–3 предзагруженных демо-кейса + `Dockerfile` и `docker-compose.yml`

### Рывок 3 — Интеграция в `main` (12 декабря)
- [ ] Ревью и мёрж всех 5 Pull Request в `main` с зелёным CI
- [ ] Сквозной прогон `dvc repro` на реальных данных
- [ ] Подключение реальных весов `models/best.pt` и геоаналитики в FastAPI

### Рывок 4 — Docker, демо и прогон защиты (13–14 декабря)
- [ ] Проверка сборки и запуска `docker compose up` на чистом окружении
- [ ] Проверка всех предзагруженных демо-кейсов на карте (офлайн-устойчивость)
- [ ] Выгрузка графиков MLflow, паспорта сплита и галереи ошибок в презентацию
- [ ] Репетиция защиты (2–3 минуты на каждого по своей ветке + ответы на вопросы комиссии)
