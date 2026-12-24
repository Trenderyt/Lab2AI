# Path и json работают с путями и отчётами; NumPy и pandas — с массивами и таблицами.
from pathlib import Path
import json
import numpy as np
import pandas as pd
# Matplotlib и seaborn строят графики; CatBoostClassifier обучает многоклассовый бустинг.
import matplotlib.pyplot as plt
import seaborn as sns
from catboost import CatBoostClassifier
# Импортируем метрики качества: долю верных ответов, отчёт по классам, матрицу ошибок, F1 и Top-K.
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    top_k_accuracy_score,
)
# train_test_split разделяет данные на независимые подвыборки.
from sklearn.model_selection import train_test_split

# BASE — папка скрипта, DATA — входные данные, OUT — результаты; создаём папку при отсутствии.
BASE = Path(__file__).resolve().parent
DATA = BASE / "data"
OUT = BASE / "outputs"
OUT.mkdir(exist_ok=True)

# df — таблица признаков YOLO, одна строка на видео.
df = pd.read_parquet(DATA / "yolo_features.parquet")
# feature_cols — имена числовых признаков; c — имя столбца. ID и истинную метку исключаем из входа модели.
feature_cols = [c for c in df.columns if c not in ("video_id", "label")]

# X — матрица признаков (244 столбца при 80 классах YOLO), y — истинные тематические метки.
X = df[feature_cols]
y = df["label"]
# classes — отсортированный список уникальных тематик.
classes = sorted(y.unique())
# label_to_idx — соответствие названия класса числовому индексу; c — класс, i — индекс.
label_to_idx = {c: i for i, c in enumerate(classes)}
# y_idx — массив числовых меток, согласованный с порядком classes.
y_idx = y.map(label_to_idx).to_numpy()

# Первое разбиение: X_train/y_train/id_train — признаки, метки и ID 70% видео; X_temp/y_temp/id_temp — оставшиеся 30%.
X_train, X_temp, y_train, y_temp, id_train, id_temp = train_test_split(
    # stratify сохраняет пропорции классов, random_state фиксирует случайное разбиение.
    X, y_idx, df["video_id"], test_size=0.30, stratify=y_idx, random_state=42
)
# Второе разбиение: X_val/y_val/id_val — валидация, X_test/y_test/id_test — тест; по 15% исходной выборки.
X_val, X_test, y_val, y_test, id_val, id_test = train_test_split(
    X_temp, y_temp, id_temp, test_size=0.50, stratify=y_temp, random_state=42
)

# model — классификатор CatBoost, последовательно добавляющий деревья для уменьшения функции потерь.
model = CatBoostClassifier(
    # iterations — максимальное число деревьев/итераций бустинга.
    iterations=1200,
    # learning_rate — масштаб вклада очередного дерева (0,05).
    learning_rate=0.05,
    # depth — глубина дерева; по умолчанию CatBoost использует симметричные деревья.
    depth=6,
    # loss_function — многоклассовая кросс-энтропия для обучения.
    loss_function="MultiClass",
    # eval_metric — та же функция для контроля качества на валидации (меньше — лучше).
    eval_metric="MultiClass",
    # random_seed — воспроизводимость случайных операций обучения.
    random_seed=42,
    # verbose — вывод прогресса каждые 200 итераций.
    verbose=200,
)
# fit обучает на train; eval_set контролирует качество на val; остановка после 100 итераций без улучшения. Тест в обучении не участвует.
model.fit(X_train, y_train, eval_set=(X_val, y_val), early_stopping_rounds=100)

# proba — матрица вероятностей тематик для тестовых видео (150 x 4 при исходной выборке).
proba = model.predict_proba(X_test)
# pred — индекс класса с максимальной вероятностью в каждой строке (axis=1).
pred = proba.argmax(axis=1)

# metrics — словарь итоговых тестовых метрик.
metrics = {
    # Accuracy — доля правильных предсказаний.
    "accuracy": float(accuracy_score(y_test, pred)),
    # Macro F1 — среднее F1 по классам с одинаковым весом каждого класса.
    "f1_macro": float(f1_score(y_test, pred, average="macro")),
    # Weighted F1 — среднее F1 с весами по числу истинных примеров класса.
    "f1_weighted": float(f1_score(y_test, pred, average="weighted")),
    # Top-2 Accuracy — доля видео, истинная метка которых входит в два наиболее вероятных класса.
    "top2_accuracy": float(top_k_accuracy_score(y_test, proba, k=2, labels=range(len(classes)))),
}
# Сохраняем метрики в JSON и выводим их в консоль.
(OUT / "metrics.json").write_text(json.dumps(metrics, indent=2, ensure_ascii=False), encoding="utf-8")
print(json.dumps(metrics, indent=2, ensure_ascii=False))

# report_txt — текстовый отчёт Precision, Recall, F1 и Support по классам с четырьмя знаками после запятой.
report_txt = classification_report(y_test, pred, target_names=classes, digits=4)
(OUT / "classification_report.txt").write_text(report_txt, encoding="utf-8")
print(report_txt)

# Confusion matrix
# cm — матрица ошибок: строки — истинные классы, столбцы — предсказанные; диагональ — верные ответы.
cm = confusion_matrix(y_test, pred)
# Создаём рисунок размером 8 x 6 дюймов.
plt.figure(figsize=(8, 6))
# heatmap отображает количества целыми числами, с названиями классов на обеих осях.
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=classes, yticklabels=classes)
# Подписываем оси и заголовок матрицы.
plt.xlabel("Predicted")
plt.ylabel("True")
plt.title("Confusion Matrix (CatBoost + YOLO)")
# Подгоняем поля, сохраняем PNG с разрешением 200 dpi и закрываем рисунок.
plt.tight_layout()
plt.savefig(OUT / "confusion_matrix.png", dpi=200)
plt.close()

# Top-20 feature importances
# imp — 20 наиболее важных признаков по оценке CatBoost; индекс серии — названия признаков.
imp = pd.Series(model.get_feature_importance(), index=feature_cols).sort_values(ascending=False).head(20)
# Создаём рисунок для рейтинга; обратный порядок помещает самый важный признак сверху горизонтальной диаграммы.
plt.figure(figsize=(9, 6))
imp[::-1].plot(kind="barh")
# Подписываем шкалу важности и заголовок, сохраняем график и освобождаем ресурсы.
plt.xlabel("Importance")
plt.title("Top-20 YOLO Features (CatBoost)")
plt.tight_layout()
plt.savefig(OUT / "feature_importance.png", dpi=200)
plt.close()

# Misclassified examples
# errors — таблица для анализа предсказаний по отдельным тестовым видео.
errors = pd.DataFrame({
    # video_id — ID тестового видео в порядке предсказаний.
    "video_id": id_test.to_numpy(),
    # true_label — истинная тематика; i — числовой индекс класса, переводимый обратно в название.
    "true_label": [classes[i] for i in y_test],
    # pred_label — предсказанная тематика.
    "pred_label": [classes[i] for i in pred],
    # pred_conf — вероятность выбранного класса; arange задаёт номера строк, pred — номера столбцов.
    "pred_conf": proba[np.arange(len(pred)), pred],
})
# Оставляем только ошибки и сортируем по убыванию уверенности модели.
errors = errors[errors["true_label"] != errors["pred_label"]].sort_values("pred_conf", ascending=False)
# Сохраняем ошибки в CSV без индекса и выводим их количество.
errors.to_csv(OUT / "errors.csv", index=False)
print(f"Errors saved: {len(errors)} -> {OUT / 'errors.csv'}")
