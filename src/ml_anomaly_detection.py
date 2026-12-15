import joblib
import pandas as pd
import numpy as np

from sklearn.ensemble import IsolationForest
from sklearn.neighbors import LocalOutlierFactor
from sklearn.svm import OneClassSVM

from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix
)

from config import PROCESSED_DATA_DIR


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

    fpr = fp / (fp + tn) if (fp + tn) else 0

    print(f"\n========== {model_name} ==========")
    print("Precision:", round(precision, 4))
    print("Recall:", round(recall, 4))
    print("F1-score:", round(f1, 4))
    print("False Positive Rate:", round(fpr, 4))


def run_ml_detection():

    input_path = PROCESSED_DATA_DIR / "features.csv"

    if not input_path.exists():
        raise FileNotFoundError(
            "features.csv not found. Complete Day 3 first."
        )

    df = pd.read_csv(input_path)
    MODEL_DIR = PROCESSED_DATA_DIR.parent.parent / "models"
    MODEL_DIR.mkdir(parents=True, exist_ok=True)

    print("Dataset loaded:", df.shape)

    # Do not include labels or identifiers as model inputs.
    feature_columns = [
        "transaction_value",
        "log_transaction_value",
        "price_deviation_pct",
        "quantity_deviation",
        "trades_per_symbol",
        "hour",
        "day_of_week"
    ]

    X = df[feature_columns].replace(
        [np.inf, -np.inf], np.nan
    )

    if X.isnull().any().any():
        raise ValueError("Missing values found in model features.")

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    actual = df["is_anomaly"].astype(int)

    # Isolation Forest
    isolation_forest = IsolationForest(
        n_estimators=200,
        contamination=0.05,
        random_state=42
    )

    isolation_result = isolation_forest.fit_predict(X_scaled)
    joblib.dump(
        {
            "model": isolation_forest,
            "scaler": scaler,
            "feature_columns": feature_columns
        },
        MODEL_DIR / "isolation_forest.joblib"
    )

    print("Isolation Forest model saved!")

    df["isolation_forest_prediction"] = (
        isolation_result == -1
    ).astype(int)

    # Local Outlier Factor
    lof = LocalOutlierFactor(
        n_neighbors=20,
        contamination=0.05
    )

    lof_result = lof.fit_predict(X_scaled)

    df["lof_prediction"] = (
        lof_result == -1
    ).astype(int)
        # Separate LOF model for future unseen transactions
    lof_novelty = LocalOutlierFactor(
        n_neighbors=20,
        contamination=0.05,
        novelty=True
    )

    lof_novelty.fit(X_scaled)

    joblib.dump(
        {
            "model": lof_novelty,
            "scaler": scaler,
            "feature_columns": feature_columns
        },
        MODEL_DIR / "lof_novelty.joblib"
    )

    print("Reusable LOF model saved!")

    # One-Class SVM
    svm = OneClassSVM(
        kernel="rbf",
        gamma="scale",
        nu=0.05
    )

    svm_result = svm.fit_predict(X_scaled)
    joblib.dump(
        {
            "model": svm,
            "scaler": scaler,
            "feature_columns": feature_columns
        },
        MODEL_DIR / "one_class_svm.joblib"
    )

    print("One-Class SVM model saved!")

    df["one_class_svm_prediction"] = (
        svm_result == -1
    ).astype(int)

    # Evaluate models
    evaluate_model(
        actual,
        df["isolation_forest_prediction"],
        "ISOLATION FOREST"
    )

    evaluate_model(
        actual,
        df["lof_prediction"],
        "LOCAL OUTLIER FACTOR"
    )

    evaluate_model(
        actual,
        df["one_class_svm_prediction"],
        "ONE-CLASS SVM"
    )

    # Save results
    output_path = (
        PROCESSED_DATA_DIR / "ml_anomaly_results.csv"
    )

    df.to_csv(output_path, index=False)

    print("\nMachine learning detection completed!")
    print("Total records:", len(df))
    print(
        "Isolation Forest detections:",
        df["isolation_forest_prediction"].sum()
    )
    print(
        "LOF detections:",
        df["lof_prediction"].sum()
    )
    print(
        "One-Class SVM detections:",
        df["one_class_svm_prediction"].sum()
    )
    print("Saved to:", output_path)


if __name__ == "__main__":
    run_ml_detection()
