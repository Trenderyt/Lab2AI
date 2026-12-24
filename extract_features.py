# JSON нужен для чтения списка видео; Path формирует пути к файлам.
import json
from pathlib import Path
# OpenCV декодирует видео; NumPy работает с массивами; pandas формирует таблицу.
import cv2
import numpy as np
import pandas as pd
# tqdm показывает прогресс, YOLO загружает детектор объектов.
from tqdm import tqdm
from ultralytics import YOLO

# BASE — папка скрипта, DATA — папка данных, VIDEOS — исходные MP4, OUT_PARQUET — итоговая таблица признаков.
BASE = Path(__file__).resolve().parent
DATA = BASE / "data"
VIDEOS = DATA / "videos"
OUT_PARQUET = DATA / "yolo_features.parquet"

# FRAMES_PER_VIDEO — максимум кадров на ролик; CONF_THRESHOLD — минимальная уверенность детекции (25%).
FRAMES_PER_VIDEO = 16
CONF_THRESHOLD = 0.25


# sample_frames извлекает равномерно распределённые кадры: video_path — путь к видео, n_frames — желаемое число кадров.
def sample_frames(video_path: Path, n_frames: int = FRAMES_PER_VIDEO):
    # cap — объект OpenCV для чтения и перемотки видео.
    cap = cv2.VideoCapture(str(video_path))
    # Если файл не открывается, возвращаем пустой список.
    if not cap.isOpened():
        return []
    # total — число кадров по метаданным видео; при некорректном значении прекращаем чтение.
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if total <= 0:
        cap.release()
        return []
    # indices — номера кадров от первого до последнего с равномерным шагом; короткие видео дают меньше 16 кадров.
    indices = np.linspace(0, total - 1, num=min(n_frames, total), dtype=int)
    # frames — список успешно декодированных изображений; idx — номер очередного кадра.
    frames = []
    for idx in indices:
        # Перемещаем позицию чтения к выбранному кадру.
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(idx))
        # ok — успешность чтения, frame — массив пикселей изображения в формате OpenCV (BGR).
        ok, frame = cap.read()
        if ok and frame is not None:
            frames.append(frame)
    # Освобождаем ресурс декодера и возвращаем изображения.
    cap.release()
    return frames


# main выполняет весь этап извлечения признаков для выбранной коллекции.
def main():
    # rows — список записей JSONL; line — строка файла, пустые строки пропускаются.
    rows = [json.loads(line) for line in (DATA / "selected.jsonl").open(encoding="utf-8-sig") if line.strip()]
    # model — предобученная YOLO11n; её веса здесь не обучаются.
    model = YOLO("yolo11n.pt")  # лёгкая модель; при мощном GPU можно yolo11s.pt
    # num_classes — число классов объектов детектора (обычно 80 для COCO), не число тематик видео.
    num_classes = len(model.names)

    # records — будущие строки таблицы; item — метаданные одного ролика.
    records = []
    for item in tqdm(rows, desc="Extracting YOLO features"):
        # vid — идентификатор видео, label — истинная тематика, path — путь к MP4, frames — извлечённые изображения.
        vid = item["video_id"]
        label = item["label"]
        path = VIDEOS / f"{vid}.mp4"
        frames = sample_frames(path)

        # counts[c] — суммарное число детекций класса c во всех кадрах.
        counts = np.zeros(num_classes, dtype=np.float32)
        # presence[c] — число кадров, где класс c встретился хотя бы один раз.
        presence = np.zeros(num_classes, dtype=np.float32)
        # conf_sum[c] — сумма оценок уверенности всех детекций класса c.
        conf_sum = np.zeros(num_classes, dtype=np.float32)
        # total_dets — общее число детекций всех классов, включая повторения между кадрами.
        total_dets = 0.0

        # used_frames — знаменатель для средних; минимум 1 защищает от деления на ноль.
        used_frames = max(len(frames), 1)
        if frames:
            # results — результаты YOLO по каждому кадру; predict выполняет детекцию с заданным порогом без подробного вывода.
            results = model.predict(frames, conf=CONF_THRESHOLD, verbose=False)
            # res — результат одного кадра, содержащий рамки, классы и уверенности.
            for res in results:
                # seen_in_frame — множество классов текущего кадра, исключающее повторный учёт присутствия.
                seen_in_frame = set()
                if res.boxes is not None and len(res.boxes) > 0:
                    # cls_ids — числовые идентификаторы классов рамок; переносим тензор на CPU и преобразуем в NumPy.
                    cls_ids = res.boxes.cls.cpu().numpy().astype(int)
                    # confs — оценки уверенности соответствующих рамок в формате float32.
                    confs = res.boxes.conf.cpu().numpy().astype(np.float32)
                    # cid — индекс класса объекта, cf — уверенность его детекции; пары соответствуют одним и тем же рамкам.
                    for cid, cf in zip(cls_ids, confs):
                        # Увеличиваем счётчик класса, сумму уверенности и общий счётчик; отмечаем присутствие класса.
                        counts[cid] += 1.0
                        conf_sum[cid] += cf
                        total_dets += 1.0
                        seen_in_frame.add(cid)
                # Каждый обнаруженный класс увеличивает частоту присутствия только один раз за кадр.
                for cid in seen_in_frame:
                    presence[cid] += 1.0

        # feat — словарь признаков одного видео. ID и метка сохраняются отдельно от числовых признаков.
        feat = {
            "video_id": vid,
            "label": label,
            # frames_sampled — фактическое число кадров, total_detections — число рамок.
            "frames_sampled": float(len(frames)),
            "total_detections": total_dets,
            # detections_per_frame — среднее число рамок на кадр.
            "detections_per_frame": total_dets / used_frames,
            # unique_classes — число различных обнаруженных классов (ненулевых счётчиков).
            "unique_classes": float(np.count_nonzero(counts)),
        }
        # cid — индекс класса COCO, name — его текстовое название; формируем три признака на класс.
        for cid, name in model.names.items():
            # cnt — число детекций класса, включая повторения одного объекта в разных кадрах.
            feat[f"cnt_{name}"] = float(counts[cid])
            # freq — доля кадров с присутствием класса, от 0 до 1.
            feat[f"freq_{name}"] = float(presence[cid] / used_frames)
            # mean_conf — средняя уверенность по детекциям класса; если их нет, записываем 0.
            feat[f"mean_conf_{name}"] = float(conf_sum[cid] / counts[cid]) if counts[cid] > 0 else 0.0

        # Добавляем готовую строку видео (даже при отсутствии прочитанных кадров).
        records.append(feat)

    # df — таблица: при 80 классах 244 числовых признака и два служебных столбца.
    df = pd.DataFrame(records)
    # Parquet сохраняет таблицу без индекса; shape показывает число строк и столбцов.
    df.to_parquet(OUT_PARQUET, index=False)
    print(f"Saved {OUT_PARQUET} with shape {df.shape}")


# Запускаем обработку только при непосредственном запуске скрипта.
if __name__ == "__main__":
    main()
