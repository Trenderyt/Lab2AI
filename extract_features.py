import json
from pathlib import Path
import cv2
import numpy as np
import pandas as pd
from tqdm import tqdm
from ultralytics import YOLO

BASE = Path(__file__).resolve().parent
DATA = BASE / "data"
VIDEOS = DATA / "videos"
OUT_PARQUET = DATA / "yolo_features.parquet"

FRAMES_PER_VIDEO = 16
CONF_THRESHOLD = 0.25


def sample_frames(video_path: Path, n_frames: int = FRAMES_PER_VIDEO):
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        return []
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if total <= 0:
        cap.release()
        return []
    indices = np.linspace(0, total - 1, num=min(n_frames, total), dtype=int)
    frames = []
    for idx in indices:
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(idx))
        ok, frame = cap.read()
        if ok and frame is not None:
            frames.append(frame)
    cap.release()
    return frames


def main():
    rows = [json.loads(line) for line in (DATA / "selected.jsonl").open(encoding="utf-8-sig") if line.strip()]
    model = YOLO("yolo11n.pt")  # лёгкая модель; при мощном GPU можно yolo11s.pt
    num_classes = len(model.names)

    records = []
    for item in tqdm(rows, desc="Extracting YOLO features"):
        vid = item["video_id"]
        label = item["label"]
        path = VIDEOS / f"{vid}.mp4"
        frames = sample_frames(path)

        counts = np.zeros(num_classes, dtype=np.float32)
        presence = np.zeros(num_classes, dtype=np.float32)
        conf_sum = np.zeros(num_classes, dtype=np.float32)
        total_dets = 0.0

        used_frames = max(len(frames), 1)
        if frames:
            results = model.predict(frames, conf=CONF_THRESHOLD, verbose=False)
            for res in results:
                seen_in_frame = set()
                if res.boxes is not None and len(res.boxes) > 0:
                    cls_ids = res.boxes.cls.cpu().numpy().astype(int)
                    confs = res.boxes.conf.cpu().numpy().astype(np.float32)
                    for cid, cf in zip(cls_ids, confs):
                        counts[cid] += 1.0
                        conf_sum[cid] += cf
                        total_dets += 1.0
                        seen_in_frame.add(cid)
                for cid in seen_in_frame:
                    presence[cid] += 1.0

        feat = {
            "video_id": vid,
            "label": label,
            "frames_sampled": float(len(frames)),
            "total_detections": total_dets,
            "detections_per_frame": total_dets / used_frames,
            "unique_classes": float(np.count_nonzero(counts)),
        }
        for cid, name in model.names.items():
            feat[f"cnt_{name}"] = float(counts[cid])
            feat[f"freq_{name}"] = float(presence[cid] / used_frames)
            feat[f"mean_conf_{name}"] = float(conf_sum[cid] / counts[cid]) if counts[cid] > 0 else 0.0

        records.append(feat)

    df = pd.DataFrame(records)
    df.to_parquet(OUT_PARQUET, index=False)
    print(f"Saved {OUT_PARQUET} with shape {df.shape}")


if __name__ == "__main__":
    main()