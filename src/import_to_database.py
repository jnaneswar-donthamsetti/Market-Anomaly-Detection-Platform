
from pathlib import Path
import sys

import pandas as pd

# Add project root to Python path
BASE_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE_DIR))

from database.database import Base, engine, SessionLocal
from database.models import Alert, Investigation


PROCESSED_DIR = BASE_DIR / "data" / "processed"

ALERTS_FILE = PROCESSED_DIR / "alerts.csv"
INVESTIGATIONS_FILE = PROCESSED_DIR / "investigations.csv"


def import_alerts(db):
    if not ALERTS_FILE.exists():
        raise FileNotFoundError(ALERTS_FILE)

    df = pd.read_csv(ALERTS_FILE)

    required = [
        "alert_id",
        "transaction_id",
        "risk_score",
        "risk_level",
        "priority",
        "alert_status"
    ]

    missing = set(required) - set(df.columns)
    if missing:
        raise ValueError(f"Missing alert columns: {missing}")

    imported = 0
    updated = 0

    for _, row in df.iterrows():
        alert = db.query(Alert).filter_by(
            alert_id=str(row["alert_id"])
        ).first()

        if alert is None:
            alert = Alert(alert_id=str(row["alert_id"]))
            db.add(alert)
            imported += 1
        else:
            updated += 1

        alert.transaction_id = int(row["transaction_id"])
        alert.risk_score = float(row["risk_score"])
        alert.risk_level = str(row["risk_level"])
        alert.priority = int(row["priority"])
        alert.alert_status = str(row["alert_status"])

    db.flush()

    print(f"Alerts imported: {imported}")
    print(f"Alerts updated: {updated}")


def import_investigations(db):
    if not INVESTIGATIONS_FILE.exists():
        raise FileNotFoundError(INVESTIGATIONS_FILE)

    df = pd.read_csv(INVESTIGATIONS_FILE)

    required = [
        "investigation_id",
        "alert_id",
        "transaction_id",
        "investigation_status",
        "disposition",
        "assigned_analyst",
        "analyst_comments"
    ]

    missing = set(required) - set(df.columns)
    if missing:
        raise ValueError(
            f"Missing investigation columns: {missing}"
        )

    imported = 0
    updated = 0

    for _, row in df.iterrows():
        investigation = db.query(Investigation).filter_by(
            investigation_id=str(row["investigation_id"])
        ).first()

        if investigation is None:
            investigation = Investigation(
                investigation_id=str(row["investigation_id"])
            )
            db.add(investigation)
            imported += 1
        else:
            updated += 1

        investigation.alert_id = str(row["alert_id"])
        investigation.transaction_id = int(row["transaction_id"])
        investigation.investigation_status = str(
            row["investigation_status"]
        )
        investigation.disposition = str(row["disposition"])
        investigation.assigned_analyst = str(
            row["assigned_analyst"]
        )
        investigation.analyst_comments = str(
            row["analyst_comments"]
        ) if pd.notna(row["analyst_comments"]) else ""

    print(f"Investigations imported: {imported}")
    print(f"Investigations updated: {updated}")


def main():
    Base.metadata.create_all(bind=engine)

    db = SessionLocal()

    try:
        import_alerts(db)
        import_investigations(db)

        db.commit()

        print("\nDatabase import completed successfully!")

        print("Total alerts:", db.query(Alert).count())
        print(
            "Total investigations:",
            db.query(Investigation).count()
        )

    except Exception:
        db.rollback()
        raise

    finally:
        db.close()


if __name__ == "__main__":
    main()
