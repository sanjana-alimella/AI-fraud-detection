import os
from datetime import datetime, timedelta

import numpy as np
import pandas as pd


def generate_dataset(records: int = 50000, output_path: str = "dataset/upi_transactions.csv") -> None:
    rng = np.random.default_rng(seed=42)

    statuses = np.array(["Successful", "Pending", "Failed"])
    status_probs = np.array([0.88, 0.08, 0.04])

    start_time = datetime.now() - timedelta(days=365)

    rows = []
    for idx in range(records):
        tx_id = f"TXN{rng.integers(10**10, 10**12)}"
        user = f"user{rng.integers(1000, 99999)}"
        provider = rng.choice(["upi", "okicici", "ybl", "paytm", "axl"])
        upi_id = f"{user}@{provider}"

        amount = float(np.round(rng.lognormal(mean=7.2, sigma=0.8), 2))
        amount = min(amount, 70000.0)

        tx_time = start_time + timedelta(minutes=int(rng.integers(0, 365 * 24 * 60)))
        status = rng.choice(statuses, p=status_probs)
        receiver = rng.choice(
            [
                "Amit Traders",
                "Neha Stores",
                "City Hospital",
                "Quick Recharge",
                "Metro Retail",
                "Suman Services",
                "Anita Foods",
                "Online Bazaar",
            ]
        )

        hour = tx_time.hour
        risky_hour = 1 if (hour <= 5 or hour >= 23) else 0
        short_txn = 1 if len(tx_id) < 12 else 0

        base_risk = 0.04
        base_risk += 0.16 if amount > 12000 else 0.0
        base_risk += 0.12 if risky_hour else 0.0
        base_risk += 0.20 if status == "Failed" else 0.0
        base_risk += 0.08 if status == "Pending" else 0.0
        base_risk += 0.07 if short_txn else 0.0

        # Inject explicit fraud rings with repeated suspicious attributes.
        if rng.random() < 0.06:
            amount = float(np.round(rng.uniform(20000, 65000), 2))
            status = rng.choice(["Pending", "Failed", "Successful"], p=[0.4, 0.35, 0.25])
            receiver = rng.choice(["Wallet Refund", "Prize Dept", "Escrow Safe", "Claim Office"])
            base_risk += 0.35

        fraud_probability = min(base_risk + rng.normal(0, 0.03), 0.98)
        is_fraud = 1 if rng.random() < fraud_probability else 0

        rows.append(
            {
                "transaction_id": tx_id,
                "upi_id": upi_id,
                "amount": amount,
                "transaction_time": tx_time.isoformat(timespec="seconds"),
                "payment_status": status,
                "receiver_name": receiver,
                "hour": hour,
                "is_night": risky_hour,
                "upi_length": len(upi_id),
                "receiver_length": len(receiver),
                "txn_id_length": len(tx_id),
                "status_num": {"Successful": 0, "Pending": 1, "Failed": 2}[status],
                "has_at": 1,
                "short_txn_id": short_txn,
                "is_fraud": is_fraud,
            }
        )

    df = pd.DataFrame(rows)
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    df.to_csv(output_path, index=False)

    fraud_rate = (df["is_fraud"].mean() * 100).round(2)
    print(f"Generated {len(df)} records at {output_path}")
    print(f"Fraud rate: {fraud_rate}%")


if __name__ == "__main__":
    generate_dataset(records=50000)
