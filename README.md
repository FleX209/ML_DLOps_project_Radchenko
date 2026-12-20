Проект-ДЗ по предмету ML/DLOps. Радченко Глеб Александрович

Предсказываем цену ночи в объявлении Inside Airbnb. Таблица читается из S3, предобработка и Ridge собраны в один sklearn Pipeline

## Данные

Бакет `mlops26-course-bucket`, объект `prepared/train.csv`, endpoint `https://storage.yandexcloud.net`

5724 строки. Цель - колонка `price`. В признаки не беремм `listing_id` и `snapshot_date`

Числовые: `latitude`, `longitude`, `accommodates`, `bathrooms`, `bedrooms`, `beds`, `minimum_nights` Категориальные: `neighbourhood_cleansed`, `property_type`, `room_type`. Пропуски в числах заполняются медианой

## Структура

- `01_training.ipynb` - чтение из S3, разбиение, модель и метрики
- `02_pipeline.ipynb` - тот же Pipeline, сохранение в `artifacts/model.pkl` и проверка после загрузки
- `train.py` - то же обучение скриптом
- `api.py` - `POST /predict`, модель грузится при старте
- `Dockerfile.train`,`Dockerfile.api`, `compose.yaml`
- `03_mlflow.ipynb` - два запуска Ridge и сравнение в MLflow
- `tests/` - pytest без S3 и без Docker
- `.github/workflows/tests.yml` - те же тесты в GitHub Actions
- `app.py` - Streamlit по CSV с предсказаниями
- `data/base_pred.csv`, `data/new_pred.csv` - примеры для Streamlit
- `requirements.txt`,`.env.example`

`model.pkl` при запуске появляется

## S3

Нужны переменные из `.env.example`

- `AWS_ACCESS_KEY_ID`
- `AWS_SECRET_ACCESS_KEY`
- `S3_ENDPOINT_URL`
- `S3_BUCKET`
- `S3_KEY`
- `MODEL_DIR`


```bash
pip install -r requirements.txt
jupyter lab
```

## Запуск

Из корня проекта, когда `.env` запонлили:

```bash
docker compose up --build
```

Сначала сервис `train` читает S3, по итогу пишет `model.pkl` в volume. После кода 0 поднимается `api` на порту 8000

Пример запроса:

```bash
curl -X POST http://127.0.0.1:8000/predict \
  -H "Content-Type: application/json" \
  -d '{"latitude":51.51,"longitude":-0.14,"accommodates":2,"bathrooms":1,"bedrooms":1,"beds":1,"minimum_nights":2,"neighbourhood_cleansed":"Westminster","property_type":"Entire rental unit","room_type":"Entire home/apt"}'
```

Ответ: `{"price": 231.72}`.

`bathrooms`, `bedrooms`, `beds` и `minimum_nights` можно не передавать, пропуск заполнит сохранённый Pipeline

Остановить: `docker compose down`.

## MLflow

Ноутбук `03_mlflow.ipynb` пишет эксперименты в локальный `mlflow.db`. Два запуска с разным `alpha`, в каждом параметры, MAE и R2 на тесте и `model.pkl` как артефакт. Сравнение через `mlflow.search_runs()`. Отдельный сервер не нужен.

## Тесты

```bash
pytest
```

Маленькая таблица, подмена S3, сохранение Pipeline и `POST /predict` через TestClient. Живой Docker и настоящий бакет не нужны.

## Streamlit

```bash
streamlit run app.py
```

Откроется http://127.0.0.1:8501. Если CSV не загружать, берутся `data/base_pred.csv` и `data/new_pred.csv`. В файле нужна колонка `pred`. Можно загрузить свою базовую и новую выборку: приложение покажет число объектов, статистики и сравнение распределений.
