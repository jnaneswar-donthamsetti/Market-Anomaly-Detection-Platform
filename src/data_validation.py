
import pandas as pd
import numpy as np

from config import (
    RAW_DATASET,
    PROCESSED_DATA_DIR,
    BASE_DIR
)


def validate_dataset():

    raw_path = RAW_DATASET
    clean_path = PROCESSED_DATA_DIR / "cleaned_trades.csv"
    feature_path = PROCESSED_DATA_DIR / "features.csv"
    results_path = (
        PROCESSED_DATA_DIR / "statistical_baseline_results.csv"
    )

    # Check required files
    required_files = [
        raw_path,
        clean_path,
        feature_path,
        results_path
    ]

    for file_path in required_files:
        if not file_path.exists():
            raise FileNotFoundError(
                f"Required file is missing: {file_path}"
            )

    # Load datasets
    raw_df = pd.read_csv(raw_path)
    clean_df = pd.read_csv(clean_path)
    feature_df = pd.read_csv(feature_path)
    results_df = pd.read_csv(results_path)

    checks = []

    def add_check(name, passed, details):
        checks.append({
            "Check": name,
            "Status": "PASS" if passed else "FAIL",
            "Details": details
        })

    # 1. Dataset row counts
    add_check(
        "Raw dataset loaded",
        len(raw_df) > 0,
        f"{len(raw_df)} records"
    )

    add_check(
        "Cleaned dataset loaded",
        len(clean_df) > 0,
        f"{len(clean_df)} records"
    )

    # 2. Required columns
    required_columns = [
        "transaction_id",
        "timestamp",
        "symbol",
        "trader_id",
        "side",
        "price",
        "quantity",
        "is_anomaly",
        "anomaly_type"
    ]

    add_check(
        "Required columns",
        all(col in clean_df.columns for col in required_columns),
        "Required columns checked"
    )

    # 3. Missing values
    missing_count = int(clean_df.isnull().sum().sum())

    add_check(
        "Missing values",
        missing_count == 0,
        f"{missing_count} missing values"
    )

    # 4. Duplicate transactions
    duplicate_count = int(
        clean_df["transaction_id"].duplicated().sum()
    )

    add_check(
        "Duplicate transactions",
        duplicate_count == 0,
        f"{duplicate_count} duplicates"
    )

    # 5. Invalid price and quantity
    invalid_count = int(
        ((clean_df["price"] <= 0) |
         (clean_df["quantity"] <= 0)).sum()
    )

    add_check(
        "Positive price and quantity",
        invalid_count == 0,
        f"{invalid_count} invalid records"
    )

    # 6. Anomaly label validation
    valid_labels = clean_df["is_anomaly"].isin([0, 1]).all()

    add_check(
        "Anomaly labels",
        valid_labels,
        "Labels must be 0 or 1"
    )

    # 7. Feature validation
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

    missing_features = [
        col for col in feature_columns
        if col not in feature_df.columns
    ]

    add_check(
        "Engineered features",
        len(missing_features) == 0,
        f"Missing features: {missing_features}"
    )

    if not missing_features:
        numeric_features = feature_df[feature_columns].to_numpy(
            dtype=float
        )

        finite_features = np.isfinite(numeric_features).all()

        add_check(
            "Feature values are finite",
            finite_features,
            "No infinite or invalid numeric feature values"
        )

    # 8. Statistical results
    result_columns = [
        "zscore_prediction",
        "modified_zscore_prediction",
        "statistical_anomaly_score"
    ]

    missing_results = [
        col for col in result_columns
        if col not in results_df.columns
    ]

    add_check(
        "Statistical baseline results",
        len(missing_results) == 0,
        f"Missing columns: {missing_results}"
    )

    # Display validation results
    report_df = pd.DataFrame(checks)

    print("\n========== DATA VALIDATION REPORT ==========")
    print(report_df.to_string(index=False))

    passed = (report_df["Status"] == "PASS").sum()
    failed = (report_df["Status"] == "FAIL").sum()

    print("\nTotal checks:", len(report_df))
    print("Passed:", passed)
    print("Failed:", failed)

    # Save validation report
    reports_dir = BASE_DIR / "reports"
    reports_dir.mkdir(parents=True, exist_ok=True)

    report_path = reports_dir / "validation_report.csv"
    report_df.to_csv(report_path, index=False)

    print("\nValidation report saved:", report_path)

    if failed > 0:
        print("\nSome checks failed. Fix them before proceeding.")
    else:
        print("\nAll validation checks passed!")


if __name__ == "__main__":
    validate_dataset()
