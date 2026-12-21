import json
import random
import re
from collections import Counter, defaultdict
from pathlib import Path
import pandas as pd

DATA = Path(__file__).resolve().parent / "data"
MIB = 1024 ** 2
MAX_MIB = 100
SEED = 42
VID_RE = re.compile(r"^[A-Za-z0-9_-]{11}$")

TARGETS = [
    ("Food and Entertaining", "Recipes", 250),
    ("Hobbies and Crafts", "Crafts", 250),
    ("Food and Entertaining", "Drinks", 250),
    ("Home and Garden", "Gardening", 250),
]

available = {}
with (DATA / "metadata.jsonl").open(encoding="utf-8-sig") as f:
    for line in f:
        line = line.strip()
        if not line:
            continue
        row = json.loads(line)
        size = row.get("size_bytes")
        vid = row.get("video_id")
        url = row.get("video_url")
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

annotations = pd.read_parquet(
    DATA / "captions.parquet",
    columns=["video_id", "category_1", "category_2"],
)
annotations = annotations[annotations["video_id"].isin(available)].drop_duplicates()

tags = defaultdict(set)
for vid, cat, label in annotations.itertuples(index=False, name=None):
    if isinstance(cat, str) and isinstance(label, str) and cat and label:
        tags[vid].add((cat, label))

groups = defaultdict(list)
for vid, pairs in tags.items():
    if len(pairs) == 1:
        groups[next(iter(pairs))].append(vid)

rng = random.Random(SEED)
rows = []
for cat, label, count in TARGETS:
    ids = sorted(groups.get((cat, label), []))
    if len(ids) < count:
        raise SystemExit(f"{cat} | {label}: only {len(ids)} available, need {count}")
    for vid in rng.sample(ids, count):
        row = available[vid]
        rows.append({
            "video_id": vid,
            "label": label,
            "video_url": row["video_url"],
            "size_bytes": row["size_bytes"],
        })

out = DATA / "selected.jsonl"
with out.open("w", encoding="utf-8", newline="\n") as f:
    for r in rows:
        f.write(json.dumps(r, ensure_ascii=False) + "\n")

print(Counter(r["label"] for r in rows))
print(f"Selected: {len(rows)} videos, {sum(r['size_bytes'] for r in rows) / 1024**3:.2f} GiB")