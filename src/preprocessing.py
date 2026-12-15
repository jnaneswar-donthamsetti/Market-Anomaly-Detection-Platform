
import pandas as pd

from config import RAW_DATASET, PROCESSED_DATA_DIR


def clean_market_data():

    # Load raw dataset
    df = pd.read_csv(RAW_DATASET)

    print("Original dataset shape:", df.shape)

    # Convert timestamp
    df["timestamp"] = pd.to_datetime(df["timestamp"])

    # Remove duplicate transactions
    duplicate_count = df.duplicated(
        subset=["transaction_id"]
    ).sum()

    df = df.drop_duplicates(
        subset=["transaction_id"]
    )

    # Handle missing values
    print("\nMissing values before cleaning:")
    print(df.isnull().sum())

    df = df.dropna(
        subset=[
            "transaction_id",
            "timestamp",
            "symbol",
            "price",
            "quantity"
        ]
    )

    # Remove invalid prices and quantities
    df = df[
        (df["price"] > 0) &
        (df["quantity"] > 0)
    ].copy()

    # Save cleaned dataset
    PROCESSED_DATA_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    output_path = (
        PROCESSED_DATA_DIR / "cleaned_trades.csv"
    )

    df.to_csv(output_path, index=False)

    print("\nData cleaning completed!")
    print("Duplicates removed:", duplicate_count)
    print("Final dataset shape:", df.shape)
    print("Saved file:", output_path)

    return df


if __name__ == "__main__":
    clean_market_data()
