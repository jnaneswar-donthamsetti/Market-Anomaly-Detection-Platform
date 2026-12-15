
from pathlib import Path

import joblib
import pandas as pd


# Project directories
BASE_DIR = Path(__file__).resolve().parent.parent
MODEL_DIR = BASE_DIR / "models"
DATA_FILE = BASE_DIR / "data" / "processed" / "features.csv"


def load_model(filename):
    """Load a previously saved model."""

    model_path = MODEL_DIR / filename

    if not model_path.exists():
        raise FileNotFoundError(
            f"Model file not found: {model_path}"
        )

    artifact = joblib.load(model_path)

    print(f"Loaded: {filename}")

    return artifact


def run_predictions():

    if not DATA_FILE.exists():
        raise FileNotFoundError(
            f"Feature dataset not found: {DATA_FILE}"
        )

    # Load sample transaction data
    df = pd.read_csv(DATA_FILE)

    sample_size = min(5, len(df))

    if sample_size == 0:
        raise ValueError("Dataset contains no records.")

    print("\nDataset loaded:", df.shape)

    # Load supervised models
    logistic_artifact = load_model(
        "logistic_regression.joblib"
    )

    rf_artifact = load_model(
        "random_forest.joblib"
    )

    # Load unsupervised models
    isolation_artifact = load_model(
        "isolation_forest.joblib"
    )

    svm_artifact = load_model(
        "one_class_svm.joblib"
    )

    lof_artifact = load_model(
        "lof_novelty.joblib"
    )

    # Prepare supervised features
    supervised_features = logistic_artifact["feature_columns"]

    X_supervised = df[
        supervised_features
    ].head(sample_size)

    # Prepare unsupervised features
    unsupervised_features = isolation_artifact[
        "feature_columns"
    ]

    X_unsupervised = df[
        unsupervised_features
    ].head(sample_size)

    # Generate supervised predictions
    logistic_predictions = logistic_artifact[
        "model"
    ].predict(X_supervised)

    rf_predictions = rf_artifact[
        "model"
    ].predict(X_supervised)

    # Generate unsupervised predictions
    def predict_unsupervised(artifact, features):

        scaled_features = artifact["scaler"].transform(
            features
        )

        raw_predictions = artifact["model"].predict(
            scaled_features
        )

        # Convert sklearn output:
        # -1 = anomaly, 1 = normal
        return (raw_predictions == -1).astype(int)

    isolation_predictions = predict_unsupervised(
        isolation_artifact,
        X_unsupervised
    )

    svm_predictions = predict_unsupervised(
        svm_artifact,
        X_unsupervised
    )

    lof_predictions = predict_unsupervised(
        lof_artifact,
        X_unsupervised
    )

    # Display results
    results = pd.DataFrame({
        "transaction_id": df.head(sample_size)[
            "transaction_id"
        ].values,
        "logistic_prediction": logistic_predictions,
        "random_forest_prediction": rf_predictions,
        "isolation_forest_prediction": isolation_predictions,
        "one_class_svm_prediction": svm_predictions,
        "lof_prediction": lof_predictions
    })

    print("\n========== MODEL PREDICTIONS ==========")
    print(results.to_string(index=False))

    # Save sample predictions
    output_path = (
        BASE_DIR
        / "data"
        / "processed"
        / "loaded_model_predictions.csv"
    )

    results.to_csv(output_path, index=False)

    print("\nPredictions saved to:", output_path)
    print("\nSaved models loaded successfully!")


if __name__ == "__main__":
    run_predictions()
