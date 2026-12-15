import joblib
import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier

from sklearn.metrics import (
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report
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

    print("\nClassification Report:")
    print(
        classification_report(
            actual, predicted, zero_division=0
        )
    )

    return {
        "Model": model_name,
        "Precision": precision,
        "Recall": recall,
        "F1_score": f1,
        "False_Positive_Rate": fpr
    }


def run_supervised_models():

    input_path = PROCESSED_DATA_DIR / "features.csv"

    if not input_path.exists():
        raise FileNotFoundError(
            "features.csv not found. Complete Day 3 first."
        )

    df = pd.read_csv(input_path)
        # Create models directory
    MODEL_DIR = PROCESSED_DATA_DIR.parent.parent / "models"
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    

    print("Dataset loaded:", df.shape)

    # Features: do not include IDs, labels or anomaly_type.
    feature_columns = [
        "transaction_value",
        "log_transaction_value",
        "price_deviation",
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

    y = df["is_anomaly"].astype(int)

    # Stratified split preserves class proportions.
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=42,
        stratify=y
    )

    print("\nTraining records:", len(X_train))
    print("Testing records:", len(X_test))
    print("Training anomaly proportion:", round(y_train.mean(), 4))
    print("Testing anomaly proportion:", round(y_test.mean(), 4))

    results = []

    # Logistic Regression pipeline
    logistic_model = Pipeline([
        ("scaler", StandardScaler()),
        ("model", LogisticRegression(
            class_weight="balanced",
            max_iter=1000,
            random_state=42
        ))
    ])

    logistic_model.fit(X_train, y_train)
    joblib.dump(
        {
            "model": logistic_model,
            "feature_columns": feature_columns
        },
        MODEL_DIR / "logistic_regression.joblib"
    )

    print("Logistic Regression model saved!")

    # Save the trained model

    logistic_predictions = logistic_model.predict(X_test)

    results.append(
        evaluate_model(
            y_test,
            logistic_predictions,
            "LOGISTIC REGRESSION"
        )
    )

    # Random Forest
    random_forest = RandomForestClassifier(
        n_estimators=200,
        class_weight="balanced",
        random_state=42,
        n_jobs=-1
    )

    random_forest.fit(X_train, y_train)

    joblib.dump(
        {
            "model": random_forest,
            "feature_columns": feature_columns
        },
        MODEL_DIR / "random_forest.joblib"
    )

    print("Random Forest model saved!")

    rf_predictions = random_forest.predict(X_test)

    results.append(
        evaluate_model(
            y_test,
            rf_predictions,
            "RANDOM FOREST"
        )
    )

  
    # Save model comparison
    results_df = pd.DataFrame(results)

    output_path = (
        PROCESSED_DATA_DIR / "supervised_model_comparison.csv"
    )

    results_df.to_csv(output_path, index=False)

    # Save predictions with transaction IDs
    prediction_df = X_test.copy()

    prediction_df.insert(
        0,
        "transaction_id",
        df.loc[X_test.index, "transaction_id"].values
    )

    prediction_df["actual_anomaly"] = y_test.values
    prediction_df["logistic_prediction"] = logistic_predictions
    prediction_df["random_forest_prediction"] = rf_predictions

    prediction_path = (
        PROCESSED_DATA_DIR / "supervised_predictions.csv"
    )

    prediction_df.to_csv(prediction_path, index=False)

    print("\n========== MODEL COMPARISON ==========")
    print(results_df.to_string(index=False))

    print("\nSupervised learning completed!")
    print("Comparison saved to:", output_path)
    print("Predictions saved to:", prediction_path)


if __name__ == "__main__":
    run_supervised_models()
