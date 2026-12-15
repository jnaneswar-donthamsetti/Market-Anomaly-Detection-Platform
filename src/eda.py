
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from config import PROCESSED_DATA_DIR, BASE_DIR


def perform_eda():

    file_path = PROCESSED_DATA_DIR / "cleaned_trades.csv"

    df = pd.read_csv(file_path)

    print("\n========== MARKET DATA ANALYSIS ==========")

    # Basic information
    print("\nDataset shape:")
    print(df.shape)

    # Statistical summary
    print("\nStatistical summary:")
    print(df[["price", "quantity"]].describe())

    # Anomaly distribution
    print("\nAnomaly distribution:")
    print(df["anomaly_type"].value_counts())

    # Stock-wise transaction count
    print("\nTransactions by stock:")
    print(df["symbol"].value_counts())

    # Average price by stock
    print("\nAverage price by stock:")
    print(df.groupby("symbol")["price"].mean())

    # Create output folder
    output_dir = BASE_DIR / "reports" / "figures"
    output_dir.mkdir(parents=True, exist_ok=True)

    # Plot 1: Normal vs anomalous transactions
    plt.figure(figsize=(7, 5))
    sns.countplot(data=df, x="is_anomaly")
    plt.title("Normal vs Anomalous Transactions")
    plt.xlabel("Anomaly (0 = Normal, 1 = Anomaly)")
    plt.ylabel("Number of Transactions")
    plt.savefig(output_dir / "anomaly_distribution.png")
    plt.close()

    # Plot 2: Price distribution
    plt.figure(figsize=(8, 5))
    sns.histplot(data=df, x="price", bins=50, kde=True)
    plt.title("Market Price Distribution")
    plt.savefig(output_dir / "price_distribution.png")
    plt.close()

    # Plot 3: Quantity distribution
    plt.figure(figsize=(8, 5))
    sns.histplot(data=df, x="quantity", bins=50, kde=True)
    plt.title("Trading Quantity Distribution")
    plt.savefig(output_dir / "quantity_distribution.png")
    plt.close()

    # Plot 4: Anomalies by type
    plt.figure(figsize=(8, 5))
    sns.countplot(data=df, x="anomaly_type")
    plt.title("Anomalies by Type")
    plt.xticks(rotation=15)
    plt.savefig(output_dir / "anomaly_types.png")
    plt.close()

    print("\nEDA completed successfully!")
    print("Charts saved in:", output_dir)


if __name__ == "__main__":
    perform_eda()
