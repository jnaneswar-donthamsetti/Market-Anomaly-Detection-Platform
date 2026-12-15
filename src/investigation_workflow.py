
import pandas as pd
from datetime import datetime, timezone

from config import PROCESSED_DATA_DIR, BASE_DIR


def create_investigation_records():

    input_path = PROCESSED_DATA_DIR / "alerts.csv"

    if not input_path.exists():
        raise FileNotFoundError(
            "alerts.csv not found. Complete Day 9 first."
        )

    alerts = pd.read_csv(input_path)

    if alerts.empty:
        print("No alerts available for investigation.")
        return

    # Create investigation records
    investigations = alerts[
        [
            "alert_id",
            "transaction_id",
            "risk_score",
            "risk_level",
            "alert_status"
        ]
    ].copy()

    investigations["investigation_id"] = [
        f"INV-{i:06d}"
        for i in range(1, len(investigations) + 1)
    ]

    investigations["investigation_status"] = "PENDING"

    investigations["disposition"] = "NOT_REVIEWED"

    investigations["analyst_comments"] = ""

    investigations["assigned_analyst"] = "UNASSIGNED"

    investigations["created_at"] = datetime.now(
        timezone.utc
    ).isoformat()

    investigations["reviewed_at"] = ""

    # Arrange columns
    investigations = investigations[
        [
            "investigation_id",
            "alert_id",
            "transaction_id",
            "risk_score",
            "risk_level",
            "investigation_status",
            "disposition",
            "assigned_analyst",
            "analyst_comments",
            "created_at",
            "reviewed_at"
        ]
    ]

    # Save investigation records
    output_path = (
        PROCESSED_DATA_DIR / "investigations.csv"
    )

    investigations.to_csv(output_path, index=False)

    print("\n========== INVESTIGATION WORKFLOW ==========")

    print("Total alerts:", len(alerts))

    print(
        "Pending investigations:",
        len(investigations)
    )

    print("\nInvestigation sample:")

    print(investigations.head(10).to_string(index=False))

    print("\nInvestigation records saved to:")
    print(output_path)

    # Create disposition summary
    summary = (
        investigations["disposition"]
        .value_counts()
        .reset_index()
    )

    summary.columns = ["disposition", "count"]

    summary_path = BASE_DIR / "reports" / "investigation_summary.csv"

    summary_path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    summary.to_csv(summary_path, index=False)

    print("\nInvestigation summary saved to:")
    print(summary_path)


if __name__ == "__main__":
    create_investigation_records()
