"""Select and download HowTo100M videos from the TornadoLabs mirror."""

# argparse обрабатывает команды запуска; json читает записи; random выбирает видео; re проверяет ID.
import argparse
import json
import random
import re
# shutil ищет curl и проверяет диск; subprocess запускает внешнюю программу скачивания.
import shutil
import subprocess
# Counter считает классы, defaultdict группирует записи; ThreadPoolExecutor выполняет загрузки параллельно, as_completed выдаёт завершённые задачи.
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

# DATA — каталог данных; MIB — байты в мебибайте; VID_RE — шаблон 11-символьного ID.
DATA = Path(__file__).resolve().parent / "data"
MIB = 1024 ** 2
VID_RE = re.compile(r"^[A-Za-z0-9_-]{11}$")


# candidates возвращает группы однозначно размеченных видео и их метаданные; max_mib — ограничение размера в МиБ.
def candidates(max_mib: int):
    # pandas читает таблицу тематических аннотаций.
    import pandas as pd

    # available — словарь ID -> метаданные; meta_path — путь к JSONL.
    available = {}
    meta_path = DATA / "metadata.jsonl"
    # f — открытый файл, line — текст одной записи; пропускаем пустые строки.
    with meta_path.open(encoding="utf-8-sig") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            # row — метаданные ролика; size — байты, vid — ID, url — адрес скачивания.
            row = json.loads(line)
            size = row.get("size_bytes")
            vid = row.get("video_id")
            url = row.get("video_url")
            # Проверяем публикацию, формат ID, HTTPS и допустимый размер файла.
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

    # annotations — таблица ID и двух уровней категорий.
    annotations = pd.read_parquet(
        DATA / "captions.parquet",
        columns=["video_id", "category_1", "category_2"],
    )
    # Оставляем доступные ID и удаляем дубликаты разметки.
    annotations = annotations[annotations["video_id"].isin(available)].drop_duplicates()

    # tags — уникальные пары категорий для каждого видео; category — общая категория, label — целевой класс.
    tags = defaultdict(set)
    for vid, category, label in annotations.itertuples(index=False, name=None):
        if isinstance(category, str) and isinstance(label, str) and category and label:
            tags[vid].add((category, label))

    # groups — списки ID по парам категорий; pairs — множество пар одного видео.
    groups = defaultdict(list)
    for vid, pairs in tags.items():
        if len(pairs) == 1:
            # pair — единственная пара категорий; неоднозначные ролики исключаются.
            pair = next(iter(pairs))
            groups[pair].append(vid)

    return groups, available


# show выводит количество доступных видео по классам; args — параметры командной строки.
def show(args):
    # groups — группы кандидатов; второй результат не используется.
    groups, _ = candidates(args.max_mib)
    print(f"Available unambiguous videos, <= {args.max_mib} MiB:")
    # category и label — названия категорий, ids — список роликов; фильтр category необязателен.
    for (category, label), ids in sorted(groups.items()):
        if args.category is None or category == args.category:
            print(f"{category} | {label} | {len(ids)}")


# select формирует выборку для одной общей категории и заданных классов; args содержит настройки отбора.
def select(args):
    # groups — кандидаты по классам, available — метаданные; rng — генератор с фиксированным seed.
    groups, available = candidates(args.max_mib)
    rng = random.Random(args.seed)

    # Не допускаем повторяющихся имён классов.
    if len(set(args.classes)) != len(args.classes):
        raise SystemExit("Duplicate class names.")

    # rows — итоговая выборка; label — очередной класс, ids — отсортированные кандидаты.
    rows = []
    for label in args.classes:
        ids = sorted(groups.get((args.category, label), []))
        # При нехватке роликов завершаем работу до записи файла.
        if len(ids) < args.count:
            raise SystemExit(
                f"{label}: only {len(ids)} available; need {args.count}. No selection written."
            )
        # sample выбирает разные ID без возвращения; vid — выбранный ID, row — его метаданные.
        for vid in rng.sample(ids, args.count):
            row = available[vid]
            # Записываем ID, истинную метку, URL и ожидаемый размер.
            rows.append(
                {
                    "video_id": vid,
                    "label": label,
                    "video_url": row["video_url"],
                    "size_bytes": row["size_bytes"],
                }
            )

    # target — выходной JSONL; f — файл записи, row — одна запись.
    target = DATA / "selected.jsonl"
    with target.open("w", encoding="utf-8", newline="\n") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    # Counter показывает баланс классов; r — запись выборки; размер переводится из байтов в ГиБ.
    print(Counter(r["label"] for r in rows))
    print(
        f"Selected: {len(rows)} videos, "
        f"{sum(r['size_bytes'] for r in rows) / 1024**3:.2f} GiB"
    )
    print(f"Saved: {target}")


# download скачивает выбранные видео; args.workers задаёт число параллельных задач.
def download(args):
    # curl — путь к установленной программе curl.exe или curl.
    curl = shutil.which("curl.exe") or shutil.which("curl")
    if not curl:
        raise SystemExit("curl.exe not found.")

    # selected_path — список выбранных роликов; rows — прочитанные записи, f — файл, line — строка JSONL.
    selected_path = DATA / "selected.jsonl"
    with selected_path.open(encoding="utf-8-sig") as f:
        rows = [json.loads(line) for line in f if line.strip()]

    # ids — идентификаторы всех записей; r — отдельная запись. Проверяем отсутствие дублей и пустой выборки.
    ids = [r["video_id"] for r in rows]
    if not rows or len(set(ids)) != len(ids):
        raise SystemExit("Empty selection or duplicate video IDs.")

    # row — запись для проверки формата ID, размера и HTTPS-адреса перед скачиванием.
    for row in rows:
        if (
            not VID_RE.match(row["video_id"])
            or not isinstance(row["size_bytes"], int)
            or row["size_bytes"] <= 0
            or not row["video_url"].startswith("https://")
        ):
            raise SystemExit("Invalid selection row.")

    # folder — каталог MP4; создаём его вместе с родительскими папками при необходимости.
    folder = DATA / "videos"
    folder.mkdir(parents=True, exist_ok=True)

    # one скачивает один ролик по метаданным row и возвращает ID, признак успеха и сообщение.
    def one(row):
        # vid — ID, size — ожидаемый размер, path — готовый MP4, partial — временный файл незавершённой загрузки.
        vid = row["video_id"]
        size = row["size_bytes"]
        path = folder / f"{vid}.mp4"
        partial = folder / f"{vid}.mp4.part"

        # Готовый файл нужного размера повторно не скачиваем; слишком большой или полный временный файл удаляем.
        if path.exists() and path.stat().st_size == size:
            return vid, True, "already downloaded"
        if partial.exists() and partial.stat().st_size >= size:
            partial.unlink()

        # message — последнее сообщение об ошибке; предусмотрено до трёх попыток.
        message = "failed"
        for _ in range(3):
            # resume — возможность продолжить частично скачанный файл.
            resume = partial.exists() and 0 < partial.stat().st_size < size
            # cmd — аргументы curl: переход по перенаправлениям, ошибка при HTTP-сбое, тихий режим с выводом ошибок.
            cmd = [
                curl,
                "--location",
                "--fail",
                "--silent",
                "--show-error",
                # Ограничение подключения — 30 секунд; прерывание при скорости ниже 1024 байт/с в течение 60 секунд.
                "--connect-timeout",
                "30",
                "--speed-limit",
                "1024",
                "--speed-time",
                "60",
            ]
            # При наличии частичного файла просим curl продолжить загрузку с текущего размера.
            if resume:
                cmd += ["--continue-at", "-"]
            cmd += ["--output", str(partial), row["video_url"]]

            # result — результат запуска curl: код завершения и текст вывода/ошибок.
            result = subprocess.run(cmd, capture_output=True, text=True, errors="replace")
            # Успех требует нулевого кода завершения и точного совпадения размера; затем переименовываем временный файл.
            if result.returncode == 0 and partial.exists() and partial.stat().st_size == size:
                partial.replace(path)
                return vid, True, "downloaded"

            # message — текст ошибки curl либо сообщение о несовпадении размера.
            message = result.stderr.strip() or "size mismatch"
            # Удаляем частичный файл при HTTP-ошибке (22), проблемах докачки (33, 36) или достижении ожидаемого размера без успеха.
            if partial.exists() and (
                result.returncode in (22, 33, 36) or partial.stat().st_size >= size
            ):
                partial.unlink()

        # После исчерпания попыток возвращаем признак неудачи.
        return vid, False, message

    # needed — верхняя оценка требуемого места в байтах для ещё не готовых видео (r — запись).
    needed = sum(
        r["size_bytes"]
        for r in rows
        if not (
            (folder / f"{r['video_id']}.mp4").exists()
            and (folder / f"{r['video_id']}.mp4").stat().st_size == r["size_bytes"]
        )
    )
    # Сравниваем требуемый объём со свободным местом на диске.
    if shutil.disk_usage(folder).free < needed:
        raise SystemExit(
            f"Insufficient free disk space: need up to {needed / 1024**3:.2f} GiB."
        )

    # failed — список ID неудачных загрузок.
    failed = []
    # pool — пул потоков с ограничением workers; futures — объекты задач скачивания, r — запись видео.
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = [pool.submit(one, r) for r in rows]
        # i — число завершённых задач, fut — завершённая задача; vid, ok, message — её результат.
        for i, fut in enumerate(as_completed(futures), 1):
            vid, ok, message = fut.result()
            if not ok:
                failed.append(vid)
            # Показываем прогресс сразу, без ожидания сброса буфера вывода.
            print(f"[{i}/{len(rows)}] {vid}: {message} | failed: {len(failed)}", flush=True)

    # Выводим число успешных загрузок; при ошибках возвращаем ненулевой код завершения.
    print(f"Success: {len(rows) - len(failed)}/{len(rows)}")
    if failed:
        print("Failed IDs:", ", ".join(failed))
        raise SystemExit(1)


# positive проверяет положительность числового аргумента; value — исходная строка, n — целое число.
def positive(value):
    n = int(value)
    if n <= 0:
        raise argparse.ArgumentTypeError("must be positive")
    return n


# main определяет интерфейс командной строки и запускает выбранную операцию.
def main():
    # parser — основной обработчик аргументов; sub — набор обязательных подкоманд.
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    # ls — команда list: категория необязательна, максимальный размер по умолчанию 100 МиБ; обработчик show.
    ls = sub.add_parser("list")
    ls.add_argument("--category")
    ls.add_argument("--max-mib", type=positive, default=100)
    ls.set_defaults(func=show)

    # sel — команда select: обязательны категория и список классов; count — число видео на класс (75 по умолчанию), max-mib — размер, seed — зерно.
    sel = sub.add_parser("select")
    sel.add_argument("--category", required=True)
    sel.add_argument("--classes", nargs="+", required=True)
    sel.add_argument("--count", type=positive, default=75)
    sel.add_argument("--max-mib", type=positive, default=100)
    sel.add_argument("--seed", type=int, default=42)
    sel.set_defaults(func=select)

    # dl — команда download: workers — число потоков (8 по умолчанию); обработчик download.
    dl = sub.add_parser("download")
    dl.add_argument("--workers", type=positive, default=8)
    dl.set_defaults(func=download)

    # args — разобранные аргументы; func — функция, назначенная выбранной подкоманде.
    args = parser.parse_args()
    args.func(args)


# Запускаем интерфейс только при непосредственном запуске файла.
if __name__ == "__main__":
    main()
