# План работы и прогресс проекта (7–18 декабря)

Финальная защита: **18 декабря (пятница)** (предзащита пройдена 15 декабря).

---

## 4 рывка до защиты

### Рывок 1 — Стартовый каркас и контракты (7 декабря)
- [x] Инициализировать репозиторий `sat-change-monitor` с веткой `main` и защитой PR
- [x] Зафиксировать единые контракты (`src/contracts.py`): `manifest.csv`, `split.csv`, `models/config.json`, `report.json`
- [x] Поднять заглушки всех 5 модулей + генератор синтетических GeoTIFF 64×64 (`tests/fixtures/`)
- [x] Настроить `pytest` smoke-тест и GitHub Actions CI

### Рывок 2 — Базовые модули в 5 ветках (8–14 декабря)
- [x] **Славик (`feat/data-tiling`)**:
  - [x] Скрипт скачивания среза `blanchon/LEVIR_CDPlus` (1 train + 1 test shard), `burn2scar/sample.zip` и 2 пар Copernicus Sentinel-2 (Rhodes & Maui 2023)
  - [x] Тайлинг `256×256` с перекрытием + расчёт `cloud_pct` и фильтрация облачных тайлов
  - [x] DVC-стадии `fetch`, `tile` (`dvc.yaml`) и валидный `data/processed/manifest.csv`
- [x] **Гриша (`feat/geo-split`)**:
  - [x] Приведение растров к единому стандарту GeoTIFF (`CRS/GSD`)
  - [x] Блочный сплит без пространственных утечек (`block_size=3`, буфер `drop`) → `data/splits/split.csv`
  - [x] Автотест `tests/test_no_leakage.py`, паспорт сплита и `ruff` CI
- [x] **Радион (`feat/cv-model`)**:
  - [x] Обучение `U-Net` (`ResNet34`, 6 каналов `[before, after]`) на срезе `buildings` (версии `v1→v3`, `Test F1 = 0.7412`)
  - [x] Логирование в MLflow (IoU, F1, Precision, Recall) + подбор оптимального порога на `val` (`0.60`)
  - [x] Экспорт `models/best.pt` (`v0.2-weights`) + `models/config.json`, реальный `predict_tile()` и галерея ошибок FP/FN
- [x] **Вика (`feat/geo-analytics`)**:
  - [x] Спектральные индексы `NDVI`, `NBR`, `dNBR`, `NDBI` + фильтрация облаков (`before_scl | after_scl`) и сезонных ложных срабатываний
  - [x] Морфологическая очистка маски, векторизация в GeoJSON (`EPSG:4326`), расчёт площадей в локальной UTM (`м²`/`га`) и `report.json`
- [x] **Антон (`feat/api-demo`)**:
  - [x] FastAPI (`/health`, `/cases`, `/analyze`) с тайловым инференсом на целой сцене и авто-порогами
  - [x] Интерактивная карта Leaflet (слои «до / после» + полигоны GeoJSON + сводка площадей)
  - [x] 8 предзагруженных демо-кейсов (`demo_cases/`) + `Dockerfile` и `docker-compose.yml`

### Рывок 3 — Интеграция в `main` (14–15 декабря)
- [x] Ревью и мёрж всех Pull Request (#6–#19) в `main` с зелёным CI (`ruff` + `46 passed`)
- [x] Сквозной прогон `dvc repro` на реальных данных
- [x] Подключение реальных весов `models/best.pt` и геоаналитики в FastAPI + проверка живого демо на предзащите

### Рывок 4 — Доработки к финальной защите и репетиция (15–18 декабря)
- [x] Актуализация `README.md` (Prod vs Dev структура, Docker, ресурсы, границы применимости)
- [ ] Адаптивность UI под мобильный экран (`@media (max-width: 768px)` + `invalidateSize`) и докачка `models/best.pt` в `Dockerfile`
- [ ] Сборка финальной презентации (10–12 слайдов, QR-код на репозиторий, баланс 10% / 50% / 40%)
- [ ] Репетиция защиты на 5 человек и подготовка шпаргалки ответов на вопросы комиссии
