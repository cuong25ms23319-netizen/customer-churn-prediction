"""Thử coi churn là "điểm bất thường": autoencoder, One-Class SVM, Isolation Forest.

Các model này chỉ học từ khách KHÔNG churn của tập train, rồi chấm tập val: khách càng "lạ"
càng bị coi là sắp rời đi. So với XGBoost có giám sát (model v1) trên cùng tập val.

Kết luận: cả ba chỉ ngang đoán ngẫu nhiên, nên nhóm không dùng hướng này.

Chạy: python scripts/try_anomaly.py
Kết quả: reports/anomaly_baselines.md
"""

from sklearn.ensemble import IsolationForest
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.neural_network import MLPRegressor
from sklearn.svm import OneClassSVM

from churn.bundle import encode, load_bundle, predict_proba
from churn.config import REPO_ROOT
from churn.data import clean, load_raw, load_split


def main():
    bundle = load_bundle(REPO_ROOT / "models/v1")
    df = clean(load_raw(REPO_ROOT / "data/raw/telco.csv"))
    train, val, _ = load_split(df, REPO_ROOT / "splits/split_v1.json")

    X_train = encode(bundle.preprocessor, train)
    X_val = encode(bundle.preprocessor, val)
    y_train, y_val = train["y"].to_numpy(), val["y"].to_numpy()
    stayed = X_train[y_train == 0]  # chỉ khách không churn

    # Điểm càng cao = càng giống khách sắp rời đi
    scores = {"XGBoost có giám sát (v1)": predict_proba(bundle, val)}
    svm = OneClassSVM(nu=0.1, gamma="scale").fit(stayed)
    scores["One-Class SVM"] = -svm.decision_function(X_val)
    forest = IsolationForest(random_state=42).fit(stayed)
    scores["Isolation Forest"] = -forest.decision_function(X_val)
    autoencoder = MLPRegressor(hidden_layer_sizes=(16, 4, 16), max_iter=500, random_state=42)
    autoencoder.fit(stayed, stayed)
    scores["Autoencoder (lỗi tái tạo)"] = ((autoencoder.predict(X_val) - X_val) ** 2).mean(axis=1)

    lines = [
        "# Churn như điểm bất thường: không dùng được",
        "",
        f"Tập val, n = {len(y_val)}, tỉ lệ churn {y_val.mean():.3f} (= AP của đoán ngẫu nhiên).",
        "Các model một lớp chỉ học từ khách không churn của tập train.",
        "",
        "| Cách | AP | ROC-AUC |",
        "| --- | --- | --- |",
    ]
    for name, score in scores.items():
        ap = average_precision_score(y_val, score)
        auc = roc_auc_score(y_val, score)
        lines.append(f"| {name} | {ap:.3f} | {auc:.3f} |")
    lines += [
        "",
        'Vì sao: khách churn không phải khách "lạ". Hợp đồng theo tháng, mới dùng vài tháng là',
        "kiểu khách rất phổ biến, nhưng lại hay rời đi. Có đủ nhãn thì học có giám sát tốt hơn.",
    ]
    out = REPO_ROOT / "reports/anomaly_baselines.md"
    out.write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
