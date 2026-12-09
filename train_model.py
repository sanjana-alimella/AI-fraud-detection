import os
import pickle

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, precision_score, recall_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler


BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATASET_PATH = os.path.join(BASE_DIR, "dataset", "upi_transactions.csv")
MODEL_DIR = os.path.join(BASE_DIR, "models")


FEATURE_COLUMNS = [
    "amount",
    "amount_ge_10000",
    "hour",
    "is_night",
    "upi_length",
    "receiver_length",
    "txn_id_length",
    "status_num",
    "has_at",
    "short_txn_id",
]


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    feat = pd.DataFrame()
    feat["amount"] = df["amount"].astype(float)
    feat["amount_ge_10000"] = (df["amount"] >= 10000).astype(int)
    feat["hour"] = pd.to_datetime(df["transaction_time"], errors="coerce").dt.hour.fillna(12).astype(int)
    feat["is_night"] = ((feat["hour"] <= 5) | (feat["hour"] >= 23)).astype(int)
    feat["upi_length"] = df["upi_id"].astype(str).str.len()
    feat["receiver_length"] = df["receiver_name"].astype(str).str.len()
    feat["txn_id_length"] = df["transaction_id"].astype(str).str.len()
    feat["status_num"] = df["payment_status"].map({"Successful": 0, "Pending": 1, "Failed": 2}).fillna(1).astype(int)
    feat["has_at"] = df["upi_id"].astype(str).str.contains("@").astype(int)
    feat["short_txn_id"] = (feat["txn_id_length"] < 12).astype(int)
    return feat


def save_pickle(obj, path: str) -> None:
    with open(path, "wb") as file_obj:
        pickle.dump(obj, file_obj)


def main() -> None:
    if not os.path.exists(DATASET_PATH):
        raise FileNotFoundError("Dataset not found. Run dataset/generate_dataset.py first.")

    df = pd.read_csv(DATASET_PATH)
    features = build_features(df)
    labels = df["is_fraud"].astype(int)

    X_train, X_test, y_train, y_test = train_test_split(
        features, labels, test_size=0.2, random_state=42, stratify=labels
    )

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    rf_model = RandomForestClassifier(n_estimators=250, random_state=42, class_weight="balanced")
    lr_model = LogisticRegression(max_iter=1200, class_weight="balanced", random_state=42)
    if_model = IsolationForest(
        n_estimators=200,
        contamination=max(0.01, float(np.mean(y_train))),
        random_state=42,
    )

    rf_model.fit(X_train_scaled, y_train)
    lr_model.fit(X_train_scaled, y_train)
    if_model.fit(X_train_scaled)

    rf_pred = rf_model.predict(X_test_scaled)
    lr_pred = lr_model.predict(X_test_scaled)

    combined_prob = 0.5 * rf_model.predict_proba(X_test_scaled)[:, 1] + 0.5 * lr_model.predict_proba(X_test_scaled)[:, 1]
    combined_pred = (combined_prob >= 0.5).astype(int)

    metrics = {
        "rf_accuracy": accuracy_score(y_test, rf_pred),
        "rf_precision": precision_score(y_test, rf_pred, zero_division=0),
        "rf_recall": recall_score(y_test, rf_pred, zero_division=0),
        "lr_accuracy": accuracy_score(y_test, lr_pred),
        "lr_precision": precision_score(y_test, lr_pred, zero_division=0),
        "lr_recall": recall_score(y_test, lr_pred, zero_division=0),
        "ensemble_accuracy": accuracy_score(y_test, combined_pred),
        "ensemble_precision": precision_score(y_test, combined_pred, zero_division=0),
        "ensemble_recall": recall_score(y_test, combined_pred, zero_division=0),
    }

    os.makedirs(MODEL_DIR, exist_ok=True)
    save_pickle(rf_model, os.path.join(MODEL_DIR, "random_forest.pkl"))
    save_pickle(lr_model, os.path.join(MODEL_DIR, "logistic_regression.pkl"))
    save_pickle(if_model, os.path.join(MODEL_DIR, "isolation_forest.pkl"))
    save_pickle(scaler, os.path.join(MODEL_DIR, "scaler.pkl"))

    print("Training complete.")
    for key, value in metrics.items():
        print(f"{key}: {value:.4f}")


if __name__ == "__main__":
    main()
