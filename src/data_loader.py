
import pandas as pd
from config import RAW_DATASET


def load_market_data():

    if not RAW_DATASET.exists():
        raise FileNotFoundError(
            "Dataset not found. Run generate_data.py first."
        )

    df = pd.read_csv(RAW_DATASET)

    df["timestamp"] = pd.to_datetime(df["timestamp"])

    print("\nDataset loaded successfully!")

    print("\nFirst 5 records:")
    print(df.head())

    print("\nDataset shape:")
    print(df.shape)

    print("\nColumn names:")
    print(df.columns.tolist())

    print("\nDataset information:")
    df.info()

    print("\nMissing values:")
    print(df.isnull().sum())

    return df


if __name__ == "__main__":
    load_market_data()
