"""Hai experiment nghiên cứu: coi churn là "điểm bất thường".

- E05 Autoencoder: học tái tạo khách KHÔNG churn; lỗi tái tạo càng lớn càng giống khách sắp rời.
- E06 One-Class SVM: học biên của khách KHÔNG churn; càng nằm ngoài biên càng giống khách sắp rời.
- Isolation Forest chạy thêm để so sánh, không đánh số.

Cả hai chỉ học từ khách không churn của tập train và được chấm trên tập val, cùng thước đo với
E00–E04. Tập test vẫn khoá: các experiment này không được chấm trên test. Hệ thống đang chạy
(XGBoost v1) không đổi.

Chạy: python scripts/try_anomaly.py
Kết quả: reports/anomaly_baselines.md và reports/experiments_research.csv
"""

import csv

from sklearn.ensemble import IsolationForest
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.neural_network import MLPRegressor
from sklearn.svm import OneClassSVM

from churn.bundle import encode, load_bundle, predict_proba
from churn.config import REPO_ROOT
from churn.data import clean, load_raw, load_split
from churn.evaluate import lift_at_10


def main():
    bundle = load_bundle(REPO_ROOT / "models/v1")
    df = clean(load_raw(REPO_ROOT / "data/raw/telco.csv"))
    train, val, _ = load_split(df, REPO_ROOT / "splits/split_v1.json")

    X_train = encode(bundle.preprocessor, train)
    X_val = encode(bundle.preprocessor, val)
    y_train, y_val = train["y"].to_numpy(), val["y"].to_numpy()
    stayed = X_train[y_train == 0]  # chỉ khách không churn

    # (id, model, phương pháp, điểm: càng cao càng giống khách sắp rời đi)
    runs = [("E02", "XGBoost (v1)", "Scale Positive Weight", predict_proba(bundle, val))]

    autoencoder = MLPRegressor(hidden_layer_sizes=(16, 4, 16), max_iter=500, random_state=42)
    autoencoder.fit(stayed, stayed)
    error = ((autoencoder.predict(X_val) - X_val) ** 2).mean(axis=1)
    runs.append(("E05", "Autoencoder", "Reconstruction Learning", error))

    svm = OneClassSVM(nu=0.1, gamma="scale").fit(stayed)
    runs.append(("E06", "One-Class SVM", "One-Class Learning", -svm.decision_function(X_val)))

    forest = IsolationForest(random_state=42).fit(stayed)
    forest_score = -forest.decision_function(X_val)
    runs.append(("-", "Isolation Forest", "Isolation (so sánh thêm)", forest_score))

    rows = []
    for exp_id, model, method, score in runs:
        rows.append(
            {
                "experiment_id": exp_id,
                "model": model,
                "method": method,
                "ap": round(average_precision_score(y_val, score), 6),
                "roc_auc": round(roc_auc_score(y_val, score), 6),
                "lift_at_10": round(lift_at_10(y_val, score), 6),
            }
        )

    with open(REPO_ROOT / "reports/experiments_research.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    lines = [
        "# E05 Autoencoder và E06 One-Class SVM: churn như điểm bất thường",
        "",
        f"Tập val, n = {len(y_val)}, tỉ lệ churn {y_val.mean():.3f} (= AP của đoán ngẫu nhiên).",
        "E05 và E06 chỉ học từ khách không churn của tập train. Tập test không dùng.",
        "",
        "| Experiment | Model | Phương pháp | AP | ROC-AUC | Lift@10% |",
        "| --- | --- | --- | --- | --- | --- |",
    ]
    for r in rows:
        lines.append(
            f"| {r['experiment_id']} | {r['model']} | {r['method']} | {r['ap']:.3f} "
            f"| {r['roc_auc']:.3f} | {r['lift_at_10']:.2f} |"
        )
    lines += [
        "",
        "Kết luận: E05 và E06 chỉ ngang đoán ngẫu nhiên. Khách churn không phải khách",
        '"lạ": hợp đồng theo tháng, mới dùng vài tháng là kiểu khách rất phổ biến nhưng lại',
        "hay rời đi. Có đủ nhãn thì học có giám sát (E02) tốt hơn hẳn, nên hệ thống giữ",
        "XGBoost v1.",
    ]
    (REPO_ROOT / "reports/anomaly_baselines.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
