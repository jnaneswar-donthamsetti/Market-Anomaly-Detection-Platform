
from pathlib import Path
import pandas as pd
from fastapi.testclient import TestClient

from api.main import app

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data" / "processed"

client = TestClient(app)


def test_api_home():
    response = client.get("/")
    assert response.status_code == 200
    assert response.json()["message"] == "Market Anomaly Detection API is running"


def test_alerts_api():
    response = client.get("/alerts")
    assert response.status_code == 200
    assert isinstance(response.json(), list)


def test_investigations_api():
    response = client.get("/investigations")
    assert response.status_code == 200
    assert isinstance(response.json(), list)


def test_dashboard_summary():
    response = client.get("/dashboard/summary")
    assert response.status_code == 200
    assert isinstance(response.json(), dict)


def test_processed_files_exist():
    required_files = [
        "cleaned_trades.csv",
        "features.csv",
        "statistical_baseline_results.csv",
        "ml_anomaly_results.csv",
        "supervised_predictions.csv",
        "ensemble_results.csv",
        "alerts.csv",
        "investigations.csv"
    ]

    for filename in required_files:
        assert (DATA_DIR / filename).exists(), f"Missing file: {filename}"


def test_alert_data():
    path = DATA_DIR / "alerts.csv"
    assert path.exists()

    df = pd.read_csv(path)

    required_columns = [
        "alert_id",
        "transaction_id",
        "risk_score",
        "risk_level",
        "priority",
        "alert_status"
    ]

    for column in required_columns:
        assert column in df.columns

    assert df["alert_id"].is_unique
    assert df["risk_score"].between(0, 100).all()


def test_investigation_data():
    path = DATA_DIR / "investigations.csv"
    assert path.exists()

    df = pd.read_csv(path)

    required_columns = [
        "investigation_id",
        "alert_id",
        "transaction_id",
        "investigation_status",
        "disposition"
    ]

    for column in required_columns:
        assert column in df.columns

    assert df["investigation_id"].is_unique

def test_alert_count():
    response = client.get("/alerts")

    assert response.status_code == 200
    assert len(response.json()) == 408


def test_investigation_count():
    response = client.get("/investigations")

    assert response.status_code == 200
    assert len(response.json()) == 408


def test_dashboard_summary_values():
    response = client.get("/dashboard/summary")

    assert response.status_code == 200

    summary = response.json()

    assert summary["total_alerts"] == 408
    assert summary["total_investigations"] == 408
    assert (
        summary["pending_investigations"]
        + summary["reviewed_investigations"]
        == 408
    )


def test_alert_risk_levels():
    response = client.get("/alerts")

    assert response.status_code == 200

    alerts = response.json()

    valid_levels = {"CRITICAL", "HIGH", "MEDIUM", "LOW"}

    for alert in alerts:
        assert alert["risk_level"] in valid_levels


def test_investigation_ids_are_unique():
    response = client.get("/investigations")

    assert response.status_code == 200

    investigations = response.json()

    ids = [item["investigation_id"] for item in investigations]

    assert len(ids) == len(set(ids))


def test_reviewed_investigation_count():
    response = client.get("/dashboard/summary")

    assert response.status_code == 200

    summary = response.json()

    assert summary["reviewed_investigations"] == 1
