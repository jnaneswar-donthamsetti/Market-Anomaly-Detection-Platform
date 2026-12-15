
import pandas as pd
import numpy as np

from config import PROCESSED_DATA_DIR


def run_ensemble_model():

    # Load previous model outputs
    statistical_path = (
        PROCESSED_DATA_DIR / "statistical_baseline_results.csv"
    )

    ml_path = (
        PROCESSED_DATA_DIR / "ml_anomaly_results.csv"
    )

    supervised_path = (
        PROCESSED_DATA_DIR / "supervised_predictions.csv"
    )

    required_files = [
        statistical_path,
        ml_path,
        supervised_path
    ]

    for file_path in required_files:
        if not file_path.exists():
            raise FileNotFoundError(
                f"Required file not found: {file_path}"
            )

    statistical_df = pd.read_csv(statistical_path)
    ml_df = pd.read_csv(ml_path)
    supervised_df = pd.read_csv(supervised_path)

    # Check row alignment using transaction IDs
    if "transaction_id" not in supervised_df.columns:
        raise ValueError(
            "transaction_id missing from supervised predictions."
        )

    # Supervised predictions contain only the test subset.
    # Use the full dataset's unsupervised predictions for
    # all transactions and apply supervised scores only
    # where test predictions are available.

    result = statistical_df[
        [
            "transaction_id",
            "is_anomaly",
            "zscore_prediction",
            "modified_zscore_prediction"
        ]
    ].copy()

    result = result.merge(
        ml_df[
            [
                "transaction_id",
                "isolation_forest_prediction",
                "lof_prediction",
                "one_class_svm_prediction"
            ]
        ],
        on="transaction_id",
        how="inner",
        validate="one_to_one"
    )

    result = result.merge(
        supervised_df[
            [
                "transaction_id",
                "logistic_prediction",
                "random_forest_prediction"
            ]
        ],
        on="transaction_id",
        how="left",
        validate="one_to_one"
    )

    # Combine statistical predictions
    result["statistical_score"] = (
        result["zscore_prediction"] * 0.5
        + result["modified_zscore_prediction"] * 0.5
    )

    # Combine unsupervised predictions
    result["unsupervised_score"] = (
        result["isolation_forest_prediction"] * 0.4
        + result["lof_prediction"] * 0.3
        + result["one_class_svm_prediction"] * 0.3
    )

    # Combine supervised predictions.
    # Missing values mean the transaction was not in the test set.
    result["supervised_score"] = (
        result["logistic_prediction"] * 0.5
        + result["random_forest_prediction"] * 0.5
    )

    # Supervised predictions are used only when available.
    has_supervised_prediction = (
        result["supervised_score"].notna()
    )

    result["risk_score"] = np.where(
        has_supervised_prediction,
        (
            result["statistical_score"] * 0.25
            + result["unsupervised_score"] * 0.35
            + result["supervised_score"] * 0.40
        ) * 100,
        (
            result["statistical_score"] * 0.42
            + result["unsupervised_score"] * 0.58
        ) * 100
    )

    result["risk_score"] = (
        result["risk_score"].clip(0, 100).round(2)
    )

    # Assign risk levels
    result["risk_level"] = pd.cut(
        result["risk_score"],
        bins=[-0.01, 25, 50, 75, 100],
        labels=["LOW", "MEDIUM", "HIGH", "CRITICAL"]
    )

    # Final anomaly flag
    result["ensemble_prediction"] = (
        result["risk_score"] >= 50
    ).astype(int)

    # Save final output
    output_path = (
        PROCESSED_DATA_DIR / "ensemble_results.csv"
    )

    result.to_csv(output_path, index=False)

    print("\n========== ENSEMBLE MODEL RESULTS ==========")

    print("Total transactions:", len(result))

    print("\nRisk level distribution:")
    print(result["risk_level"].value_counts().sort_index())

    print("\nEnsemble anomaly detections:")
    print(result["ensemble_prediction"].sum())

    print("\nAverage risk score:")
    print(round(result["risk_score"].mean(), 2))

    print("\nSample results:")
    print(
        result[
            [
                "transaction_id",
                "risk_score",
                "risk_level",
                "ensemble_prediction"
            ]
        ].head(10).to_string(index=False)
    )

    print("\nEnsemble results saved to:")
    print(output_path)


if __name__ == "__main__":
    run_ensemble_model()
