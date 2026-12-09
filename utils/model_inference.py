import os
import pickle
from datetime import datetime
from typing import Dict, Tuple

import numpy as np


def _load_pickle(path: str):
    with open(path, "rb") as file_obj:
        return pickle.load(file_obj)


def _status_to_num(status: str) -> int:
    mapping = {
        "successful": 0,
        "success": 0,
        "paid": 0,
        "completed": 0,
        "credited": 0,
        "pending": 1,
        "failed": 2,
    }
    return mapping.get((status or "").lower(), 1)


def _extract_features(parsed: Dict) -> np.ndarray:
    amount = float(parsed.get("amount") or 0.0)

    tx_time = parsed.get("transaction_time")
    hour = 12
    if tx_time:
        try:
            hour = datetime.fromisoformat(tx_time).hour
        except ValueError:
            pass

    upi_id = parsed.get("upi_id") or ""
    receiver = parsed.get("receiver_name") or ""
    transaction_id = parsed.get("transaction_id") or ""

    features = np.array(
        [
            amount,
            1 if amount >= 10000 else 0,
            hour,
            1 if hour < 6 or hour > 23 else 0,
            len(upi_id),
            len(receiver.strip()),
            len(transaction_id),
            _status_to_num(parsed.get("payment_status") or "pending"),
            1 if "@" in upi_id else 0,
            1 if len(transaction_id) < 10 else 0,
        ],
        dtype=float,
    )
    return features.reshape(1, -1)


def _combine_scores(rf_prob: float, lr_prob: float, if_score: float) -> float:
    # IsolationForest gives anomaly score where lower implies anomaly.
    if_prob = float(np.clip(0.5 - if_score, 0.0, 1.0))
    final_prob = (0.45 * rf_prob) + (0.35 * lr_prob) + (0.20 * if_prob)
    return float(np.clip(final_prob, 0.0, 1.0))


def _label_from_probability(probability: float) -> Tuple[str, str]:
    if probability >= 0.75:
        return "Fraudulent Transaction", "High"
    if probability >= 0.40:
        return "Suspicious Transaction", "Medium"
    return "Safe Transaction", "Low"


def _heuristic_risk(parsed: Dict) -> float:
    """Rule-based risk adjustments for OCR edge cases and fake-like receipts."""
    risk = 0.0
    status = (parsed.get("payment_status") or "").lower()
    is_success = status in {"successful", "success", "paid", "completed", "credited"}
    transaction_id = parsed.get("transaction_id") or ""
    upi_id = parsed.get("upi_id") or ""
    tx_time = parsed.get("transaction_time")
    receiver = (parsed.get("receiver_name") or "").strip()
    amount = float(parsed.get("amount") or 0.0)
    raw = (parsed.get("raw_text") or "").lower()

    if not transaction_id:
        risk += 0.20
    if not tx_time:
        risk += 0.10
    if not receiver:
        risk += 0.05
    if not upi_id:
        risk += 0.08
    if amount <= 0:
        risk += 0.25

    if is_success and (not transaction_id or not tx_time):
        risk += 0.10

    if is_success and not upi_id:
        risk += 0.05

    suspicious_receiver_tokens = ["prize", "claim", "escrow", "lottery", "reward", "cashback"]
    if any(token in receiver.lower() for token in suspicious_receiver_tokens):
        risk += 0.20

    if status == "failed":
        risk += 0.15
    elif status == "pending":
        risk += 0.08

    # Strong consistency signals from genuine receipts should reduce risk.
    if is_success and transaction_id and tx_time and receiver and amount > 0:
        risk -= 0.20
    if "@" in upi_id and len(transaction_id) >= 10:
        risk -= 0.08

    suspicious_tokens = ["fake", "edited", "photoshop", "demo", "sample", "training"]
    if any(token in raw for token in suspicious_tokens):
        risk += 0.45

    return float(np.clip(risk, 0.0, 0.95))


def predict_transaction(parsed: Dict, model_dir: str) -> Dict:
    required_paths = {
        "rf": os.path.join(model_dir, "random_forest.pkl"),
        "lr": os.path.join(model_dir, "logistic_regression.pkl"),
        "if": os.path.join(model_dir, "isolation_forest.pkl"),
        "scaler": os.path.join(model_dir, "scaler.pkl"),
    }

    missing = [name for name, path in required_paths.items() if not os.path.exists(path)]
    if missing:
        raise FileNotFoundError(
            "Missing model artifacts. Run train_model.py first. Missing: " + ", ".join(missing)
        )

    rf_model = _load_pickle(required_paths["rf"])
    lr_model = _load_pickle(required_paths["lr"])
    if_model = _load_pickle(required_paths["if"])
    scaler = _load_pickle(required_paths["scaler"])

    features = _extract_features(parsed)
    features_scaled = scaler.transform(features)

    rf_prob = rf_model.predict_proba(features_scaled)[0][1]
    lr_prob = lr_model.predict_proba(features_scaled)[0][1]
    if_score = if_model.score_samples(features_scaled)[0]

    ml_probability = _combine_scores(rf_prob, lr_prob, if_score)
    rule_probability = _heuristic_risk(parsed)
    blended = float(np.clip((0.82 * ml_probability) + (0.18 * rule_probability), 0.0, 1.0))
    fraud_probability = blended

    # Ensure incomplete receipts are never silently marked low-risk.
    critical_missing = not parsed.get("transaction_id") or not parsed.get("transaction_time")
    if critical_missing and fraud_probability < 0.45:
        fraud_probability = 0.45

    if rule_probability >= 0.45 and fraud_probability < 0.45:
        fraud_probability = 0.45

    # Keep a clear minimum for strongly suspicious OCR text while avoiding direct jumps to high risk.
    if rule_probability >= 0.80 and fraud_probability < 0.55:
        fraud_probability = 0.55

    label, risk = _label_from_probability(fraud_probability)

    return {
        "label": label,
        "risk_level": risk,
        "fraud_probability": round(fraud_probability, 4),
        "model_scores": {
            "random_forest": round(float(rf_prob), 4),
            "logistic_regression": round(float(lr_prob), 4),
            "isolation_forest_anomaly": round(float(if_score), 4),
            "rule_based_risk": round(float(rule_probability), 4),
        },
    }
