# Система мониторинга повреждений застройки и изменений ландшафта по разновременным спутниковым снимкам

Прикладная система анализа разновременных спутниковых снимков («до / после») для мониторинга последствий ЧС: выявления изменений застройки (`buildings`) и гарей/деградации растительности (`landscape`) с экспортом полигонов в **GeoJSON**, расчётом площадей в метрической UTM-проекции и интерактивной картой на базе **FastAPI + Docker + Leaflet**.

---

## Два режима анализа

Оба режима работают через единый GeoTIFF-контракт (`src/contracts.py`), общий модуль геоаналитики (`src/analytics/`) и единое API (`src/api/`):

1. **`buildings` (CV change detection «до / после»)**
   * **Данные:** срез `blanchon/LEVIR_CDPlus` (`GSD = 0.5 м/px`, `EPSG:32614`), нарезка тайлами `256×256` с перекрытием `25%`.
   * **Модель:** `U-Net` (`segmentation-models-pytorch`, энкодер `ResNet34`, 6 каналов `[before_RGB, after_RGB]`), трекинг в MLflow, подбор порога по `F0.85` (`threshold = 0.60`).
   * **Метрики v3:** `Val F1 = 0.8693`, `Test(640) F1 = 0.7412`, `IoU = 0.5889`, `Precision = 0.7373`, `Recall = 0.7452`.
   * **Веса:** `models/best.pt` (~98 МБ) хранятся в GitHub Release `v0.2-weights` (не в Git).

2. **`landscape` (мультиспектр Sentinel-2 и индексы)**
   * **Данные:** `neet1797/burn2scar` + 2 реальные пары Sentinel-2 L2A «до / после» через Copernicus STAC API (пожары Rhodes и Maui 2023, `GSD = 10 м/px`, каналы `B02, B03, B04, B08, B11, B12` + `SCL`).
   * **Аналитика:** расчёт `NDVI`, `NBR`, `dNBR`, `NDBI`, маскирование облаков и теней по `before_scl | after_scl` (коды `SCL {3, 8, 9, 10}`), живой расчёт `cloud_pct`, фильтр сезонности, векторизация в GeoJSON (`EPSG:4326`) и подсчёт площадей в локальной UTM-проекции.
   * **Демо-кейсы:** в `demo_cases/` предзагружены 8 сцен (`3 buildings` + `5 landscape`, включая облачные сцены Maui с реальной фильтрацией по `SCL`).

---

## Команда, роли и ветки

Работа ведётся через Pull Request в ветку `main`. Перед слиянием в GitHub Actions запускаются `ruff check .`, `ruff format --check .` и `pytest -v` (46 тестов).

| Участник | Ветка | Зона ответственности |
| :--- | :--- | :--- |
| **Радион** (`@Z0rko32`) | `feat/cv-model` | Обучение `U-Net` (`v1→v3`), MLflow, подбор порога, галерея ошибок FP/FN, `src/model/` |
| **Вика** (`@Vikabh`) | `feat/geo-analytics` | Индексы `NDVI/NBR/dNBR/NDBI`, фильтрация сезонности и облаков, GeoJSON, UTM-площади (`src/analytics/`) |
| **Славик** (`@GlooshSl`) | `feat/data-tiling` | Загрузка датасетов (`LEVIR-CD+`, `burn2scar`, STAC), тайлинг `256×256`, `cloud_pct`, DVC-стадии (`src/data/`) |
| **Гриша** (`@kerty0`) | `feat/geo-split` | Валидация GeoTIFF (`CRS/GSD`), блочный сплит без spatial leakage с буфером `drop`, `test_no_leakage.py`, `ruff` CI (`src/geo/`) |
| **Антон** (`@kucheranton200`) | `feat/api-demo` | FastAPI (`/health`, `/cases`, `/analyze`), тайловый инференс, Leaflet UI, авто-пороги, `demo_cases/`, `Dockerfile` (`src/api/`) |

---

## Структура репозитория: Prod vs Dev

```text
sat-change-monitor/
├── [PROD / Runtime в Docker]
│   ├── src/contracts.py           # Единые Pydantic-схемы и валидаторы
│   ├── src/api/                   # FastAPI-сервис (/health, /cases, /analyze) и Leaflet UI
│   ├── src/model/infer.py         # Загрузка весов и инференс U-Net на тайле
│   ├── src/analytics/             # Спектральные индексы, SCL-маски, GeoJSON, площади UTM
│   ├── models/config.json         # Конфиг модели (+ models/best.pt из v0.2-weights)
│   ├── demo_cases/                # 8 предзагруженных кейсов (manifest.csv + GeoTIFF)
│   ├── requirements.txt           # Лёгкие зависимости API и геоаналитики
│   ├── Dockerfile                 # Контейнер сервиса (python:3.11-slim + PyTorch CPU)
│   └── docker-compose.yml         # Запуск сервиса на порту 8000
│
└── [DEV / Данные, обучение, CI]
    ├── src/data/                  # fetch.py, tiling.py — загрузка и нарезка 256×256
    ├── src/geo/split.py           # Блочный сплит без пространственных утечек
    ├── src/model/train.py         # Обучение U-Net + MLflow + подбор порога
    ├── src/model/dataset.py       # 6-канальный Dataset и аугментации
    ├── dvc.yaml, dvc.lock, params.yaml  # Воспроизводимый DVC-конвейер (fetch→tile→split→train)
    ├── tests/                     # 46 автотестов (smoke, no_leakage, tiling, model, analytics, api)
    ├── .github/workflows/ci.yml   # GitHub Actions (ruff + pytest)
    └── requirements-{data,ml,dev}.txt   # Зависимости для data/DVC, PyTorch/MLflow и CI
```

---

## Запуск в Docker и требования к ресурсам

Перед сборкой убедитесь, что `models/best.pt` скачан из [Release `v0.2-weights`](https://github.com/Z0rko32/sat-change-monitor/releases/tag/v0.2-weights) в папку `models/` (97.9 МБ).

```bash
docker compose up --build
```

Сервис будет доступен на `http://localhost:8000`, проверка состояния: `GET /health` (настроен `HEALTHCHECK` внутри `Dockerfile`).

| Сценарий | CPU / GPU | RAM | Диск | Примечание |
| :--- | :--- | :--- | :--- | :--- |
| **Инференс (Docker)** | 2 vCPU (GPU не требуется) | 2–4 ГБ | ~2.5 ГБ | Образ `python:3.11-slim` + PyTorch CPU + веса 98 МБ |
| **Обучение (локально)** | GPU ≥ 6–8 ГБ VRAM (RTX 3060 Ti) | 16 ГБ | ~5 ГБ | Сырые и нарезанные тайлы `LEVIR-CD+` и `Sentinel-2` |

---

## Локальная разработка и тесты

Лёгкое окружение для тестов и линтинга (без PyTorch):

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt -r requirements-dev.txt
ruff check .
ruff format --check .
pytest -v
```

Запуск веб-демо локально (из ML-окружения с PyTorch и `segmentation-models-pytorch`):

```powershell
$env:SAT_MANIFEST_PATH="demo_cases/manifest.csv"
.\.venv-ml\Scripts\uvicorn.exe src.api.app:app --port 8000
```

---

## Границы применимости

- **Пространственное разрешение:** детекция зданий (`buildings`) рассчитана на снимки ~`0.5 м/px` (домен `LEVIR-CD+`). На снимках `Sentinel-2` (`10 м/px`) отдельные здания не сегментируются — этот режим предназначен только для ландшафтных изменений (гари, вырубки, деградация растительности).
- **Облачность и тени:** при облачности >30–40% значительная часть сцены закрыта; маска `SCL` (`{3, 8, 9, 10}`) исключает облака и их тени из анализа, пропорционально уменьшая наблюдаемую площадь.
- **Условия съёмки и доменный сдвиг:** резкие тени, смещение геопривязки между снимками «до/после» и непривычный тип застройки могут давать ложные срабатывания или пропуски.
