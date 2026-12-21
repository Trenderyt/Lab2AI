from pathlib import Path
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from catboost import CatBoostClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    top_k_accuracy_score,
)
from sklearn.model_selection import train_test_split

BASE = Path(__file__).resolve().parent
DATA = BASE / "data"
OUT = BASE / "outputs"
OUT.mkdir(exist_ok=True)

df = pd.read_parquet(DATA / "yolo_features.parquet")
feature_cols = [c for c in df.columns if c not in ("video_id", "label")]

X = df[feature_cols]
y = df["label"]
classes = sorted(y.unique())
label_to_idx = {c: i for i, c in enumerate(classes)}
y_idx = y.map(label_to_idx).to_numpy()

X_train, X_temp, y_train, y_temp, id_train, id_temp = train_test_split(
    X, y_idx, df["video_id"], test_size=0.30, stratify=y_idx, random_state=42
)
X_val, X_test, y_val, y_test, id_val, id_test = train_test_split(
    X_temp, y_temp, id_temp, test_size=0.50, stratify=y_temp, random_state=42
)

model = CatBoostClassifier(
    iterations=1200,
    learning_rate=0.05,
    depth=6,
    loss_function="MultiClass",
    eval_metric="MultiClass",
    random_seed=42,
    verbose=200,
)
model.fit(X_train, y_train, eval_set=(X_val, y_val), early_stopping_rounds=100)

proba = model.predict_proba(X_test)
pred = proba.argmax(axis=1)

metrics = {
    "accuracy": float(accuracy_score(y_test, pred)),
    "f1_macro": float(f1_score(y_test, pred, average="macro")),
    "f1_weighted": float(f1_score(y_test, pred, average="weighted")),
    "top2_accuracy": float(top_k_accuracy_score(y_test, proba, k=2, labels=range(len(classes)))),
}
(OUT / "metrics.json").write_text(json.dumps(metrics, indent=2, ensure_ascii=False), encoding="utf-8")
print(json.dumps(metrics, indent=2, ensure_ascii=False))

report_txt = classification_report(y_test, pred, target_names=classes, digits=4)
(OUT / "classification_report.txt").write_text(report_txt, encoding="utf-8")
print(report_txt)

# Confusion matrix
cm = confusion_matrix(y_test, pred)
plt.figure(figsize=(8, 6))
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=classes, yticklabels=classes)
plt.xlabel("Predicted")
plt.ylabel("True")
plt.title("Confusion Matrix (CatBoost + YOLO)")
plt.tight_layout()
plt.savefig(OUT / "confusion_matrix.png", dpi=200)
plt.close()

# Top-20 feature importances
imp = pd.Series(model.get_feature_importance(), index=feature_cols).sort_values(ascending=False).head(20)
plt.figure(figsize=(9, 6))
imp[::-1].plot(kind="barh")
plt.xlabel("Importance")
plt.title("Top-20 YOLO Features (CatBoost)")
plt.tight_layout()
plt.savefig(OUT / "feature_importance.png", dpi=200)
plt.close()

# Misclassified examples
errors = pd.DataFrame({
    "video_id": id_test.to_numpy(),
    "true_label": [classes[i] for i in y_test],
    "pred_label": [classes[i] for i in pred],
    "pred_conf": proba[np.arange(len(pred)), pred],
})
errors = errors[errors["true_label"] != errors["pred_label"]].sort_values("pred_conf", ascending=False)
errors.to_csv(OUT / "errors.csv", index=False)
print(f"Errors saved: {len(errors)} -> {OUT / 'errors.csv'}")