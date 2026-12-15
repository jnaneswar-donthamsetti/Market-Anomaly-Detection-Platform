
import numpy as np
import pandas as pd

from config import (
    RAW_DATA_DIR,
    RAW_DATASET,
    TOTAL_RECORDS,
    RANDOM_STATE
)


def generate_market_data():

    np.random.seed(RANDOM_STATE)

    n = TOTAL_RECORDS

    symbols = [
        "RELIANCE",
        "TCS",
        "INFY",
        "HDFCBANK",
        "ICICIBANK"
    ]

    df = pd.DataFrame({
        "transaction_id": range(1, n + 1),
        "timestamp": pd.date_range(
            start="2026-01-01",
            periods=n,
            freq="min"
        ),
        "symbol": np.random.choice(symbols, n),
        "trader_id": np.random.randint(1001, 1101, n),
        "side": np.random.choice(["BUY", "SELL"], n),
        "price": np.random.normal(1000, 30, n).round(2),
        "quantity": np.random.randint(1, 500, n)
    })

    df["is_anomaly"] = 0
    df["anomaly_type"] = "NORMAL"

    # Generate volume anomalies
    anomaly_indices = np.random.choice(
        df.index,
        size=int(n * 0.03),
        replace=False
    )

    df.loc[anomaly_indices, "quantity"] *= 10
    df.loc[anomaly_indices, "is_anomaly"] = 1
    df.loc[anomaly_indices, "anomaly_type"] = "VOLUME_SPIKE"

    # Generate price anomalies
    remaining = df.index.difference(anomaly_indices)

    price_indices = np.random.choice(
        remaining,
        size=int(n * 0.02),
        replace=False
    )

    df.loc[price_indices, "price"] *= 1.15
    df.loc[price_indices, "is_anomaly"] = 1
    df.loc[price_indices, "anomaly_type"] = "PRICE_SPIKE"

    RAW_DATA_DIR.mkdir(parents=True, exist_ok=True)

    df.to_csv(RAW_DATASET, index=False)

    print("Market dataset generated successfully!")
    print("Total records:", len(df))
    print("Anomalies:", df["is_anomaly"].sum())
    print("Normal records:", (df["is_anomaly"] == 0).sum())
    print("Saved to:", RAW_DATASET)


if __name__ == "__main__":
    generate_market_data()
