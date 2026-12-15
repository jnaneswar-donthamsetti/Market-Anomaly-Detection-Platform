
from pathlib import Path
from datetime import datetime

import joblib
import numpy as np
import pandas as pd


# --------------------------------------------------
# PATH CONFIGURATION
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent.parent

DATA_FILE = BASE_DIR / "data" / "processed" / "cleaned_trades.csv"
MODEL_DIR = BASE_DIR / "models"
OUTPUT_FILE = BASE_DIR / "data" / "processed" / "new_transaction_predictions.csv"


# --------------------------------------------------
# LOAD HISTORICAL DATA
# --------------------------------------------------

def load_historical_data():

    if not DATA_FILE.exists():
        raise FileNotFoundError(
            "Historical dataset not found. Run preprocessing.py first."
        )

    df = pd.read_csv(DATA_FILE)

    df["timestamp"] = pd.to_datetime(df["timestamp"])

    print("\nHistorical dataset loaded:", df.shape)

    return df


# --------------------------------------------------
# CREATE FEATURES FOR A NEW TRANSACTION
# --------------------------------------------------

def create_new_transaction_features(
    historical_df,
    timestamp,
    symbol,
    trader_id,
    price,
    quantity
):

    timestamp = pd.to_datetime(timestamp)
    symbol = symbol.upper()

    if price <= 0 or quantity <= 0:
        raise ValueError("Price and quantity must be greater than zero.")

    # Historical average price for this stock
    symbol_data = historical_df[
        historical_df["symbol"].astype(str).str.upper() == symbol
    ]

    if len(symbol_data) > 0:
        avg_stock_price = symbol_data["price"].mean()
        trades_per_symbol = len(symbol_data)
    else:
        # Fallback for a symbol not present in historical data
        avg_stock_price = historical_df["price"].mean()
        trades_per_symbol = 0

    # Historical average quantity for this trader
    trader_data = historical_df[
        historical_df["trader_id"] == trader_id
    ]

    if len(trader_data) > 0:
        avg_trader_quantity = trader_data["quantity"].mean()
    else:
        # Fallback for a new trader
        avg_trader_quantity = historical_df["quantity"].mean()

    # Calculate the same features used during training
    transaction_value = price * quantity

    price_deviation = price - avg_stock_price

    price_deviation_pct = (
        price_deviation / avg_stock_price
    ) * 100

    quantity_deviation = quantity - avg_trader_quantity

    features = pd.DataFrame([{
        "transaction_value": transaction_value,
        "log_transaction_value": np.log1p(transaction_value),
        "avg_stock_price": avg_stock_price,
        "price_deviation": price_deviation,
        "price_deviation_pct": price_deviation_pct,
        "avg_trader_quantity": avg_trader_quantity,
        "quantity_deviation": quantity_deviation,
        "trades_per_symbol": trades_per_symbol,
        "hour": timestamp.hour,
        "day_of_week": timestamp.day_of_week
    }])

    if not np.isfinite(features.to_numpy(dtype=float)).all():
        raise ValueError("Invalid or infinite feature values generated.")

    return features


# --------------------------------------------------
# LOAD SAVED MODELS
# --------------------------------------------------

def load_saved_model(filename):

    model_path = MODEL_DIR / filename

    if not model_path.exists():
        raise FileNotFoundError(
            f"Model file not found: {model_path}"
        )

    artifact = joblib.load(model_path)

    print("Loaded model:", filename)

    return artifact


# --------------------------------------------------
# RUN ALL FIVE MODEL PREDICTIONS
# --------------------------------------------------

def run_predictions(features):

    logistic_artifact = load_saved_model(
        "logistic_regression.joblib"
    )

    rf_artifact = load_saved_model(
        "random_forest.joblib"
    )

    isolation_artifact = load_saved_model(
        "isolation_forest.joblib"
    )

    svm_artifact = load_saved_model(
        "one_class_svm.joblib"
    )

    lof_artifact = load_saved_model(
        "lof_novelty.joblib"
    )

    # Supervised model predictions
    logistic_features = logistic_artifact["feature_columns"]
    rf_features = rf_artifact["feature_columns"]

    logistic_prediction = logistic_artifact["model"].predict(
        features[logistic_features]
    )[0]

    rf_prediction = rf_artifact["model"].predict(
        features[rf_features]
    )[0]

    # Unsupervised model predictions
    def predict_unsupervised(artifact):

        model_features = artifact["feature_columns"]

        X = features[model_features]

        X_scaled = artifact["scaler"].transform(X)

        prediction = artifact["model"].predict(X_scaled)[0]

        # -1 means anomaly; 1 means normal
        return int(prediction == -1)

    isolation_prediction = predict_unsupervised(
        isolation_artifact
    )

    svm_prediction = predict_unsupervised(
        svm_artifact
    )

    lof_prediction = predict_unsupervised(
        lof_artifact
    )

    # Combine model predictions
    predictions = {
        "logistic_regression": int(logistic_prediction),
        "random_forest": int(rf_prediction),
        "isolation_forest": isolation_prediction,
        "one_class_svm": svm_prediction,
        "lof": lof_prediction
    }

    anomaly_votes = sum(predictions.values())

    predictions["anomaly_votes"] = anomaly_votes
    predictions["final_prediction"] = int(anomaly_votes >= 3)

    predictions["final_status"] = (
        "ANOMALY"
        if predictions["final_prediction"] == 1
        else "NORMAL"
    )

    return predictions


# --------------------------------------------------
# SAVE PREDICTIONS
# --------------------------------------------------

def save_predictions(transaction, features, predictions):

    result = {
        "transaction_id": transaction["transaction_id"],
        "timestamp": transaction["timestamp"],
        "symbol": transaction["symbol"],
        "trader_id": transaction["trader_id"],
        "side": transaction["side"],
        "price": transaction["price"],
        "quantity": transaction["quantity"],
        "transaction_value": features["transaction_value"].iloc[0],
        **predictions
    }

    result_df = pd.DataFrame([result])

    OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)

    if OUTPUT_FILE.exists():
        result_df.to_csv(
            OUTPUT_FILE,
            mode="a",
            header=False,
            index=False
        )
    else:
        result_df.to_csv(
            OUTPUT_FILE,
            index=False
        )

    print("\nPrediction saved to:", OUTPUT_FILE)


# --------------------------------------------------
# MAIN PROGRAM
# --------------------------------------------------

def main():

    print("\n======================================")
    print(" NEW MARKET TRANSACTION PREDICTION")
    print("======================================")

    historical_df = load_historical_data()

    timestamp = input(
        "\nEnter timestamp (YYYY-MM-DD HH:MM): "
    ).strip()

    symbol = input("Enter stock symbol: ").strip().upper()

    trader_id = int(input("Enter trader ID: "))

    side = input("Enter transaction side (BUY/SELL): ").strip().upper()

    if side not in ["BUY", "SELL"]:
        raise ValueError("Side must be BUY or SELL.")

    price = float(input("Enter transaction price: "))

    quantity = int(input("Enter transaction quantity: "))

    # Generate a new transaction ID
    transaction_id = int(
        pd.to_numeric(
            historical_df["transaction_id"],
            errors="coerce"
        ).max()
    ) + 1

    transaction = {
        "transaction_id": transaction_id,
        "timestamp": timestamp,
        "symbol": symbol,
        "trader_id": trader_id,
        "side": side,
        "price": price,
        "quantity": quantity
    }

    features = create_new_transaction_features(
        historical_df,
        timestamp,
        symbol,
        trader_id,
        price,
        quantity
    )

    print("\nGenerated model features:")
    print(features.to_string(index=False))

    predictions = run_predictions(features)

    print("\n======================================")
    print(" MODEL PREDICTION RESULTS")
    print("======================================")

    for model_name, prediction in predictions.items():
        print(f"{model_name}: {prediction}")

    save_predictions(
        transaction,
        features,
        predictions
    )

    print("\nNew transaction prediction completed!")


if __name__ == "__main__":
    main()
