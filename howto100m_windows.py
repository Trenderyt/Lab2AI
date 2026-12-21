"""Select and download HowTo100M videos from the TornadoLabs mirror."""

import argparse
import json
import random
import re
import shutil
import subprocess
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

DATA = Path(__file__).resolve().parent / "data"
MIB = 1024 ** 2
VID_RE = re.compile(r"^[A-Za-z0-9_-]{11}$")


def candidates(max_mib: int):
    import pandas as pd

    available = {}
    meta_path = DATA / "metadata.jsonl"
    with meta_path.open(encoding="utf-8-sig") as f:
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
                and 0 < size <= max_mib * MIB
            ):
                available[vid] = row

    annotations = pd.read_parquet(
        DATA / "captions.parquet",
        columns=["video_id", "category_1", "category_2"],
    )
    annotations = annotations[annotations["video_id"].isin(available)].drop_duplicates()

    tags = defaultdict(set)
    for vid, category, label in annotations.itertuples(index=False, name=None):
        if isinstance(category, str) and isinstance(label, str) and category and label:
            tags[vid].add((category, label))

    groups = defaultdict(list)
    for vid, pairs in tags.items():
        if len(pairs) == 1:
            pair = next(iter(pairs))
            groups[pair].append(vid)

    return groups, available


def show(args):
    groups, _ = candidates(args.max_mib)
    print(f"Available unambiguous videos, <= {args.max_mib} MiB:")
    for (category, label), ids in sorted(groups.items()):
        if args.category is None or category == args.category:
            print(f"{category} | {label} | {len(ids)}")


def select(args):
    groups, available = candidates(args.max_mib)
    rng = random.Random(args.seed)

    if len(set(args.classes)) != len(args.classes):
        raise SystemExit("Duplicate class names.")

    rows = []
    for label in args.classes:
        ids = sorted(groups.get((args.category, label), []))
        if len(ids) < args.count:
            raise SystemExit(
                f"{label}: only {len(ids)} available; need {args.count}. No selection written."
            )
        for vid in rng.sample(ids, args.count):
            row = available[vid]
            rows.append(
                {
                    "video_id": vid,
                    "label": label,
                    "video_url": row["video_url"],
                    "size_bytes": row["size_bytes"],
                }
            )

    target = DATA / "selected.jsonl"
    with target.open("w", encoding="utf-8", newline="\n") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    print(Counter(r["label"] for r in rows))
    print(
        f"Selected: {len(rows)} videos, "
        f"{sum(r['size_bytes'] for r in rows) / 1024**3:.2f} GiB"
    )
    print(f"Saved: {target}")


def download(args):
    curl = shutil.which("curl.exe") or shutil.which("curl")
    if not curl:
        raise SystemExit("curl.exe not found.")

    selected_path = DATA / "selected.jsonl"
    with selected_path.open(encoding="utf-8-sig") as f:
        rows = [json.loads(line) for line in f if line.strip()]

    ids = [r["video_id"] for r in rows]
    if not rows or len(set(ids)) != len(ids):
        raise SystemExit("Empty selection or duplicate video IDs.")

    for row in rows:
        if (
            not VID_RE.match(row["video_id"])
            or not isinstance(row["size_bytes"], int)
            or row["size_bytes"] <= 0
            or not row["video_url"].startswith("https://")
        ):
            raise SystemExit("Invalid selection row.")

    folder = DATA / "videos"
    folder.mkdir(parents=True, exist_ok=True)

    def one(row):
        vid = row["video_id"]
        size = row["size_bytes"]
        path = folder / f"{vid}.mp4"
        partial = folder / f"{vid}.mp4.part"

        if path.exists() and path.stat().st_size == size:
            return vid, True, "already downloaded"
        if partial.exists() and partial.stat().st_size >= size:
            partial.unlink()

        message = "failed"
        for _ in range(3):
            resume = partial.exists() and 0 < partial.stat().st_size < size
            cmd = [
                curl,
                "--location",
                "--fail",
                "--silent",
                "--show-error",
                "--connect-timeout",
                "30",
                "--speed-limit",
                "1024",
                "--speed-time",
                "60",
            ]
            if resume:
                cmd += ["--continue-at", "-"]
            cmd += ["--output", str(partial), row["video_url"]]

            result = subprocess.run(cmd, capture_output=True, text=True, errors="replace")
            if result.returncode == 0 and partial.exists() and partial.stat().st_size == size:
                partial.replace(path)
                return vid, True, "downloaded"

            message = result.stderr.strip() or "size mismatch"
            if partial.exists() and (
                result.returncode in (22, 33, 36) or partial.stat().st_size >= size
            ):
                partial.unlink()

        return vid, False, message

    needed = sum(
        r["size_bytes"]
        for r in rows
        if not (
            (folder / f"{r['video_id']}.mp4").exists()
            and (folder / f"{r['video_id']}.mp4").stat().st_size == r["size_bytes"]
        )
    )
    if shutil.disk_usage(folder).free < needed:
        raise SystemExit(
            f"Insufficient free disk space: need up to {needed / 1024**3:.2f} GiB."
        )

    failed = []
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = [pool.submit(one, r) for r in rows]
        for i, fut in enumerate(as_completed(futures), 1):
            vid, ok, message = fut.result()
            if not ok:
                failed.append(vid)
            print(f"[{i}/{len(rows)}] {vid}: {message} | failed: {len(failed)}", flush=True)

    print(f"Success: {len(rows) - len(failed)}/{len(rows)}")
    if failed:
        print("Failed IDs:", ", ".join(failed))
        raise SystemExit(1)


def positive(value):
    n = int(value)
    if n <= 0:
        raise argparse.ArgumentTypeError("must be positive")
    return n


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    ls = sub.add_parser("list")
    ls.add_argument("--category")
    ls.add_argument("--max-mib", type=positive, default=100)
    ls.set_defaults(func=show)

    sel = sub.add_parser("select")
    sel.add_argument("--category", required=True)
    sel.add_argument("--classes", nargs="+", required=True)
    sel.add_argument("--count", type=positive, default=75)
    sel.add_argument("--max-mib", type=positive, default=100)
    sel.add_argument("--seed", type=int, default=42)
    sel.set_defaults(func=select)

    dl = sub.add_parser("download")
    dl.add_argument("--workers", type=positive, default=8)
    dl.set_defaults(func=download)

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()