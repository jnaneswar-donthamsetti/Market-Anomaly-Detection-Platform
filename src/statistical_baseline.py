
import numpy as np
import pandas as pd

from sklearn.metrics import (
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix
)

from config import PROCESSED_DATA_DIR


def calculate_zscore(values):
    mean = values.mean()
    std = values.std()

    if std == 0 or pd.isna(std):
        return pd.Series(0.0, index=values.index)

    return (values - mean) / std


def calculate_modified_zscore(values):
    median = values.median()
    mad = (values - median).abs().median()

    if mad == 0 or pd.isna(mad):
        return pd.Series(0.0, index=values.index)

    return 0.6745 * (values - median) / mad


def evaluate_model(actual, predicted, model_name):
    precision = precision_score(
        actual, predicted, zero_division=0
    )
    recall = recall_score(
        actual, predicted, zero_division=0
    )
    f1 = f1_score(
        actual, predicted, zero_division=0
    )

    tn, fp, fn, tp = confusion_matrix(
        actual, predicted, labels=[0, 1]
    ).ravel()

    false_positive_rate = (
        fp / (fp + tn) if (fp + tn) > 0 else 0
    )

    print(f"\n========== {model_name} ==========")
    print("Precision:", round(precision, 4))
    print("Recall:", round(recall, 4))
    print("F1-score:", round(f1, 4))
    print("False Positive Rate:", round(false_positive_rate, 4))
    print("True Positives:", tp)
    print("False Positives:", fp)
    print("True Negatives:", tn)
    print("False Negatives:", fn)


def run_statistical_baseline():

    input_path = PROCESSED_DATA_DIR / "features.csv"

    if not input_path.exists():
        raise FileNotFoundError(
            "features.csv not found. Run feature_engineering.py first."
        )

    df = pd.read_csv(input_path)

    print("Dataset loaded:", df.shape)

    # Calculate Z-scores within each stock/trader group
    df["price_zscore"] = (
        df.groupby("symbol")["price"]
        .transform(calculate_zscore)
    )

    df["quantity_zscore"] = (
        df.groupby("trader_id")["quantity"]
        .transform(calculate_zscore)
    )

    # Calculate Modified Z-scores
    df["price_modified_zscore"] = (
        df.groupby("symbol")["price"]
        .transform(calculate_modified_zscore)
    )

    df["quantity_modified_zscore"] = (
        df.groupby("trader_id")["quantity"]
        .transform(calculate_modified_zscore)
    )

    # Z-score prediction
    df["zscore_prediction"] = (
        (df["price_zscore"].abs() > 3) |
        (df["quantity_zscore"].abs() > 3)
    ).astype(int)

    # Modified Z-score prediction
    df["modified_zscore_prediction"] = (
        (df["price_modified_zscore"].abs() > 3.5) |
        (df["quantity_modified_zscore"].abs() > 3.5)
    ).astype(int)

    # Combined statistical anomaly score
    df["statistical_anomaly_score"] = (
        df[
            [
                "price_zscore",
                "quantity_zscore",
                "price_modified_zscore",
                "quantity_modified_zscore"
            ]
        ].abs().max(axis=1)
    )

    actual = df["is_anomaly"]

    evaluate_model(
        actual,
        df["zscore_prediction"],
        "Z-SCORE MODEL"
    )

    evaluate_model(
        actual,
        df["modified_zscore_prediction"],
        "MODIFIED Z-SCORE MODEL"
    )

    # Save results
    output_path = (
        PROCESSED_DATA_DIR / "statistical_baseline_results.csv"
    )

    df.to_csv(output_path, index=False)

    print("\nStatistical baseline completed!")
    print("Total transactions:", len(df))
    print(
        "Z-score detected:",
        df["zscore_prediction"].sum()
    )
    print(
        "Modified Z-score detected:",
        df["modified_zscore_prediction"].sum()
    )
    print("Results saved to:", output_path)


if __name__ == "__main__":
    run_statistical_baseline()

