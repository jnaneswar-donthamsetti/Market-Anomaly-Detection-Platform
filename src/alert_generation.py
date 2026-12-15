
import pandas as pd
from datetime import datetime, timezone

from config import PROCESSED_DATA_DIR, BASE_DIR


def generate_alerts():

    input_path = PROCESSED_DATA_DIR / "ensemble_results.csv"

    if not input_path.exists():
        raise FileNotFoundError(
            "ensemble_results.csv not found. Complete Day 8 first."
        )

    df = pd.read_csv(input_path)

    required_columns = [
        "transaction_id",
        "risk_score",
        "risk_level",
        "ensemble_prediction"
    ]

    for column in required_columns:
        if column not in df.columns:
            raise ValueError(f"Missing column: {column}")

    # Select transactions flagged by the ensemble
    alerts = df[df["ensemble_prediction"] == 1].copy()

    if alerts.empty:
        print("No alerts generated. No transactions were flagged.")
        return

    # Generate unique alert IDs
    alerts.insert(
        0,
        "alert_id",
        [f"ALT-{i:06d}" for i in range(1, len(alerts) + 1)]
    )

    # Alert category
    alerts["alert_category"] = alerts["risk_level"].astype(str)

    # Priority assignment
    priority_map = {
        "CRITICAL": 1,
        "HIGH": 2,
        "MEDIUM": 3,
        "LOW": 4
    }

    alerts["priority"] = alerts["alert_category"].map(priority_map)

    # Alert descriptions
    description_map = {
        "CRITICAL": "Immediate investigation required",
        "HIGH": "Urgent investigation recommended",
        "MEDIUM": "Review transaction activity",
        "LOW": "Monitor transaction activity"
    }

    alerts["alert_description"] = (
        alerts["alert_category"].map(description_map)
    )

    # Alert status
    alerts["alert_status"] = "NEW"

    # Creation timestamp
    alerts["created_at"] = datetime.now(
        timezone.utc
    ).isoformat()

    # Sort by highest priority and highest risk score
    alerts = alerts.sort_values(
        by=["priority", "risk_score"],
        ascending=[True, False]
    )

    # Save alerts
    output_path = PROCESSED_DATA_DIR / "alerts.csv"

    alerts.to_csv(output_path, index=False)

    # Generate summary
    print("\n========== ALERT GENERATION REPORT ==========")

    print("Total transactions:", len(df))
    print("Total alerts generated:", len(alerts))

    print("\nAlerts by risk level:")
    print(alerts["alert_category"].value_counts())

    print("\nTop 10 priority alerts:")

    print(
        alerts[
            [
                "alert_id",
                "transaction_id",
                "risk_score",
                "alert_category",
                "priority",
                "alert_status"
            ]
        ].head(10).to_string(index=False)
    )

    print("\nAlerts saved to:", output_path)

    # Save alert summary
    summary_path = BASE_DIR / "reports" / "alert_summary.csv"

    summary_path.parent.mkdir(parents=True, exist_ok=True)

    summary = (
        alerts.groupby("alert_category")
        .agg(
            total_alerts=("alert_id", "count"),
            average_risk_score=("risk_score", "mean")
        )
        .reset_index()
    )

    summary.to_csv(summary_path, index=False)

    print("Alert summary saved to:", summary_path)


if __name__ == "__main__":
    generate_alerts()
