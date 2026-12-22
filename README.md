# Классификация видео с использованием объектов на основе датасета HowTo100M

Лабораторная работа № 2, вариант 17. Двухэтапная классификация видеороликов по присутствующим в кадрах объектам: извлечение признаков предобученным детектором **YOLO11n** и обучение градиентного бустинга **CatBoost** на сбалансированной подвыборке **HowTo100M**.

**Выполнили:** студенты 4 курса (группы 433, 434, 435) Н. Н. Шамотайлов, М. Д. Кондрашина, А. А. Соколов, Н. К. Кулябин.  
**Преподаватели:** М. А. Тетерин, Б. С. Клюев.

## Данные

В качестве источника используется зеркало метаданных и аннотаций [`TornadoLabs/howto100m`](https://huggingface.co) на Hugging Face (`metadata.jsonl` и `captions.parquet`).

При отборе выборки (`select_mix.py`) применяются фильтры:
- статус публикации `availability == "published"` и валидный `https://` URL;
- размер видеофайла не превышает `100 МиБ`;
- однозначная принадлежность ролика ровно к одной паре категорий `(category_1, category_2)`.

С фиксированным зерном `seed = 42` отобрано 1000 видеороликов по 4 тематически различным классам (`data/selected.jsonl`):

| Общая категория (`category_1`) | Целевой класс (`category_2`) | Видеороликов |
|---|---|---:|
| Food and Entertaining | `Recipes` | 250 |
| Hobbies and Crafts | `Crafts` | 250 |
| Food and Entertaining | `Drinks` | 250 |
| Home and Garden | `Gardening` | 250 |

Загрузка MP4-файлов в каталог `data/videos/` выполняется многопоточно (`howto100m_windows.py`, 8 потоков через `curl.exe`) с докачкой при обрывах и проверкой контрольного размера каждого файла в байтах.

## Запуск

Все команды ниже выполняются в **Windows PowerShell** в строгом хронологическом порядке:

1. Клонировать репозиторий и создать виртуальное окружение:

   ```powershell
   git clone <URL-репозитория> Lab2AI
   cd Lab2AI
   python -m venv .venv
   .\.venv\Scripts\Activate.ps1
   python -m pip install --upgrade pip
   pip install -r requirements.txt
2. Скачать исходные файлы метаданных (metadata.jsonl и captions.parquet) из зеркала TornadoLabs/howto100m на Hugging Face в каталог data/:
mkdir data -Force
curl.exe -L -C - "[https://huggingface.co/datasets/TornadoLabs/howto100m/resolve/main/metadata.jsonl](https://huggingface.co/datasets/TornadoLabs/howto100m/resolve/main/metadata.jsonl)" -o data\metadata.jsonl
curl.exe -L -C - "[https://huggingface.co/datasets/TornadoLabs/howto100m/resolve/main/captions.parquet](https://huggingface.co/datasets/TornadoLabs/howto100m/resolve/main/captions.parquet)" -o data\captions.parquet

3. Сформировать сбалансированную выборку из 1000 видеороликов (data/selected.jsonl):
python select_mix.py

4. Загрузить 1000 видеофайлов в data/videos/ с проверкой размера:
python howto100m_windows.py download --workers 8

5. Извлечь кадры и посчитать признаки детектором YOLO11n (data/yolo_features.parquet):
python extract_features.py

6. Обучить модель CatBoost и сохранить метрики, отчёты и графики в outputs/:
python train_catboost.py


## Извлечение признаков и обучение

### 1. Объектные признаки (`extract_features.py`)
- Из каждого видеоролика через OpenCV равномерно по длительности сэмплируются `16` кадров (`np.linspace`).
- На кадрах запускается предобученный на COCO (80 классов) детектор `YOLO11n` с порогом уверенности `conf = 0.25`.
- Покадровые детекции агрегируются в вектор из **244 числовых признаков** (таблица `data/yolo_features.parquet` размером `1000 × 246` с учётом `video_id` и `label`):
  - `4` общих признака сцены: `frames_sampled`, `total_detections`, `detections_per_frame`, `unique_classes`;
  - `240` признаков по 80 классам словаря COCO (по 3 на каждый класс): суммарное число появлений (`cnt_*`), доля кадров с присутствием объекта (`freq_*`) и средняя уверенность детектора (`mean_conf_*`, равна `0.0` при отсутствии детекций).

### 2. Классификатор (`train_catboost.py`)
Выборка разделена стратифицированно с фиксированным `random_state = 42`:

| Выборка | Видеороликов | Доля |
|---|---:|---:|
| Обучающая (`train`) | 700 | 70% |
| Валидационная (`val`) | 150 | 15% |
| Тестовая (`test`) | 150 | 15% |

Параметры `CatBoostClassifier`:
- `iterations = 1200`, `learning_rate = 0.05`, `depth = 6`;
- функция потерь и метрика валидации — `MultiClass`;
- ранняя остановка `early_stopping_rounds = 100`, `random_seed = 42`.

Обучение остановилось по детектору переобучения на 641-й итерации (`bestTest = 0.8564`), модель сжата до первых 642 итераций. Эксперимент выполнялся локально на Windows (PowerShell) в виртуальном окружении `.venv`.

## Результаты

Метрики рассчитаны на отложенной тестовой выборке из 150 видеороликов (`outputs/metrics.json`, `outputs/classification_report.txt`):

| Метрика | Значение |
|---|---:|
| Accuracy | **0.6533** |
| F1-score (Macro) | **0.6528** |
| F1-score (Weighted) | **0.6534** |
| Top-2 Accuracy | **0.8467** |

Качество по отдельным классам:

| Класс | Precision | Recall | F1-score | Support |
|---|---:|---:|---:|---:|
| `Crafts` | **0.7250** | **0.7632** | **0.7436** | 38 |
| `Drinks` | 0.5714 | 0.6486 | 0.6076 | 37 |
| `Gardening` | 0.7188 | 0.6053 | 0.6571 | 38 |
| `Recipes` | 0.6111 | 0.5946 | 0.6027 | 37 |

Верно классифицировано 98 из 150 роликов (65.33%). Лучше всего разделяются `Crafts` и `Gardening`. Основная доля ошибок приходится на взаимную путаницу между `Drinks` и `Recipes` (по 8 ошибок в каждую сторону) из-за общего визуального контекста кухни и пересекающегося набора посуды (`cup`, `bowl`, `bottle`). В почти 85% случаев (`Top-2 Accuracy = 0.8467`) истинная категория входит в два наиболее вероятных ответа модели.

### Матрица ошибок и важность признаков

| Матрица ошибок | Топ-20 признаков CatBoost |
|---|---|
| ![Матрица ошибок](outputs/confusion_matrix.png) | ![Важность признаков](outputs/feature_importance.png) |

Наибольший вклад в разделение классов вносят характеристики посуды, людей и растений (`mean_conf_cup`, `freq_bowl`, `cnt_bowl`, `mean_conf_person`, `mean_conf_potted plant`, `mean_conf_bottle`), а также общая плотность объектов в кадре (`detections_per_frame`, `total_detections`, `unique_classes`). Список всех 52 ошибочно классифицированных тестовых роликов с вероятностями предсказаний сохранён в `outputs/errors.csv`.

## Структура репозитория

```text
.
├── select_mix.py               # отбор сбалансированной выборки (1000 видео) из метаданных
├── howto100m_windows.py        # скачивание MP4-роликов с проверкой размера
├── extract_features.py         # сэмплирование 16 кадров и расчёт YOLO11n-признаков
├── train_catboost.py           # обучение CatBoostClassifier, расчёт метрик и графиков
├── requirements.txt            # зависимости проекта
├── Отчёт по ИИ №2.docx         # отчёт по лабораторной работе
├── data/
│   ├── selected.jsonl          # список отобранных 1000 видеороликов и их меток
│   └── yolo_features.parquet   # таблица признаков (1000 × 246)
├── outputs/
│   ├── metrics.json            # сводные метрики на тестовой выборке
│   ├── classification_report.txt # отчёт Precision / Recall / F1 по классам
│   ├── confusion_matrix.png    # матрица ошибок
│   ├── feature_importance.png  # график важности топ-20 признаков
│   ├── yolo_recipes_example.png # пример детекции объектов на кадре
│   └── errors.csv              # примеры неверных классификаций
└── README.md
