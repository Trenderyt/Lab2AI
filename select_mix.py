# json читает метаданные, random обеспечивает случайный отбор, re проверяет формат ID.
import json
import random
import re
# Counter подсчитывает классы, defaultdict создаёт пустые группы автоматически; Path и pandas работают с файлами и таблицами.
from collections import Counter, defaultdict
from pathlib import Path
import pandas as pd

# DATA — каталог входных метаданных и выходного списка.
DATA = Path(__file__).resolve().parent / "data"
# MIB — число байтов в мебибайте; MAX_MIB — предельный размер ролика.
MIB = 1024 ** 2
MAX_MIB = 100
# SEED — фиксированное зерно для воспроизводимого отбора.
SEED = 42
# VID_RE — шаблон ID из 11 допустимых символов.
VID_RE = re.compile(r"^[A-Za-z0-9_-]{11}$")

# TARGETS — тройки: общая категория, целевая метка, требуемое число видео; всего 1000.
TARGETS = [
    ("Food and Entertaining", "Recipes", 250),
    ("Hobbies and Crafts", "Crafts", 250),
    ("Food and Entertaining", "Drinks", 250),
    ("Home and Garden", "Gardening", 250),
]

# available — словарь допустимых видео: ID -> исходные метаданные.
available = {}
# f — открытый файл JSONL; line — одна запись в текстовом виде.
with (DATA / "metadata.jsonl").open(encoding="utf-8-sig") as f:
    for line in f:
        line = line.strip()
        if not line:
            continue
        # row — разобранная запись; size — размер в байтах, vid — ID, url — адрес видео.
        row = json.loads(line)
        size = row.get("size_bytes")
        vid = row.get("video_id")
        url = row.get("video_url")
        # Оставляем опубликованные записи с корректным ID, HTTPS-адресом и положительным размером не более 100 МиБ.
        if (
            row.get("availability") == "published"
            and isinstance(vid, str)
            and VID_RE.match(vid)
            and isinstance(url, str)
            and url.startswith("https://")
            and isinstance(size, int)
            and 0 < size <= MAX_MIB * MIB
        ):
            available[vid] = row

# annotations — таблица тематической разметки; читаем только ID и два уровня категорий.
annotations = pd.read_parquet(
    DATA / "captions.parquet",
    columns=["video_id", "category_1", "category_2"],
)
# Оставляем разметку доступных видео и удаляем повторяющиеся строки.
annotations = annotations[annotations["video_id"].isin(available)].drop_duplicates()

# tags — множество уникальных пар категорий для каждого ID.
tags = defaultdict(set)
# vid — ID ролика, cat — общая категория, label — целевой класс.
for vid, cat, label in annotations.itertuples(index=False, name=None):
    if isinstance(cat, str) and isinstance(label, str) and cat and label:
        tags[vid].add((cat, label))

# groups — словарь: пара категорий -> список ID; pairs — все пары конкретного видео.
groups = defaultdict(list)
for vid, pairs in tags.items():
    # Исключаем неоднозначно размеченные видео, оставляя ровно одну пару категорий.
    if len(pairs) == 1:
        groups[next(iter(pairs))].append(vid)

# rng — отдельный генератор случайных чисел с фиксированным зерном.
rng = random.Random(SEED)
# rows — итоговые записи выборки.
rows = []
# cat, label, count — категория, класс и требуемое число роликов.
for cat, label, count in TARGETS:
    # ids — отсортированные кандидаты класса; сортировка делает случайный отбор воспроизводимым.
    ids = sorted(groups.get((cat, label), []))
    # Если кандидатов недостаточно, прекращаем работу до записи результата.
    if len(ids) < count:
        raise SystemExit(f"{cat} | {label}: only {len(ids)} available, need {count}")
    # sample выбирает count различных ID без возвращения; row — метаданные выбранного видео.
    for vid in rng.sample(ids, count):
        row = available[vid]
        # Сохраняем ID, истинную метку, адрес скачивания и ожидаемый размер файла.
        rows.append({
            "video_id": vid,
            "label": label,
            "video_url": row["video_url"],
            "size_bytes": row["size_bytes"],
        })

# out — путь итогового JSONL; f — файл для записи, r — одна выбранная запись.
out = DATA / "selected.jsonl"
with out.open("w", encoding="utf-8", newline="\n") as f:
    for r in rows:
        # Каждая запись сохраняется отдельной строкой JSON с сохранением Unicode.
        f.write(json.dumps(r, ensure_ascii=False) + "\n")

# Выводим распределение по классам, число роликов и суммарный размер в ГиБ.
print(Counter(r["label"] for r in rows))
print(f"Selected: {len(rows)} videos, {sum(r['size_bytes'] for r in rows) / 1024**3:.2f} GiB")
