
import numpy as np
import pandas as pd

from config import PROCESSED_DATA_DIR


def create_market_features():

    # Step 1: Load cleaned dataset
    input_path = PROCESSED_DATA_DIR / "cleaned_trades.csv"

    if not input_path.exists():
        raise FileNotFoundError(
            "Cleaned dataset not found. "
            "Run preprocessing.py first."
        )

    df = pd.read_csv(input_path)

    print("Cleaned dataset loaded:", df.shape)

    # Step 2: Convert timestamp
    df["timestamp"] = pd.to_datetime(df["timestamp"])

    # Step 3: Transaction value
    df["transaction_value"] = (
        df["price"] * df["quantity"]
    )

    # Step 4: Log transaction value
    df["log_transaction_value"] = np.log1p(
        df["transaction_value"]
    )

    # Step 5: Average price by stock
    df["avg_stock_price"] = (
        df.groupby("symbol")["price"]
        .transform("mean")
    )

    # Step 6: Price deviation
    df["price_deviation"] = (
        df["price"] - df["avg_stock_price"]
    )

    # Step 7: Price deviation percentage
    df["price_deviation_pct"] = (
        df["price_deviation"] /
        df["avg_stock_price"]
    ) * 100

    # Step 8: Average quantity by trader
    df["avg_trader_quantity"] = (
        df.groupby("trader_id")["quantity"]
        .transform("mean")
    )

    # Step 9: Quantity deviation
    df["quantity_deviation"] = (
        df["quantity"] - df["avg_trader_quantity"]
    )

    # Step 10: Number of trades per stock
    df["trades_per_symbol"] = (
        df.groupby("symbol")["transaction_id"]
        .transform("count")
    )

    # Step 11: Extract time features
    df["hour"] = df["timestamp"].dt.hour

    df["day_of_week"] = (
        df["timestamp"].dt.dayofweek
    )

    # Step 12: Validate generated features
    feature_columns = [
        "transaction_value",
        "log_transaction_value",
        "avg_stock_price",
        "price_deviation",
        "price_deviation_pct",
        "avg_trader_quantity",
        "quantity_deviation",
        "trades_per_symbol",
        "hour",
        "day_of_week"
    ]

    if df[feature_columns].isnull().any().any():
        raise ValueError(
            "Missing values found in engineered features."
        )

    if not np.isfinite(
        df[feature_columns].to_numpy(dtype=float)
    ).all():
        raise ValueError(
            "Infinite values found in engineered features."
        )

    # Step 13: Save feature dataset
    PROCESSED_DATA_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    output_path = PROCESSED_DATA_DIR / "features.csv"

    df.to_csv(output_path, index=False)

    # Step 14: Display results
    print("\nFeature engineering completed!")
    print("Original columns:", 9)
    print("New features created:", len(feature_columns))
    print("Total columns:", len(df.columns))
    print("Dataset shape:", df.shape)

    print("\nNew feature names:")
    print(feature_columns)

    print("\nFirst 5 records:")
    print(df.head())

    print("\nSaved file:")
    print(output_path)

    return df


if __name__ == "__main__":
    create_market_features()
