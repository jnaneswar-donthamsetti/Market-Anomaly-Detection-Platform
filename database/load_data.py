
import csv

from src.config import PROCESSED_DATA_DIR
from database.database import Base, engine, SessionLocal
from database.models import Alert, Investigation


def load_csv_data():

    Base.metadata.create_all(bind=engine)

    db = SessionLocal()

    try:
        alerts_path = PROCESSED_DATA_DIR / "alerts.csv"
        investigations_path = (
            PROCESSED_DATA_DIR / "investigations.csv"
        )

        if not alerts_path.exists():
            raise FileNotFoundError(alerts_path)

        if not investigations_path.exists():
            raise FileNotFoundError(investigations_path)

        # Import alerts without duplicating existing IDs
        with open(alerts_path, "r", newline="", encoding="utf-8") as file:
            for row in csv.DictReader(file):
                existing = db.query(Alert).filter_by(
                    alert_id=row["alert_id"]
                ).first()

                if existing:
                    continue

                db.add(Alert(
                    alert_id=row["alert_id"],
                    transaction_id=int(row["transaction_id"]),
                    risk_score=float(row["risk_score"]),
                    risk_level=row["risk_level"],
                    priority=int(row["priority"]),
                    alert_status=row["alert_status"]
                ))

        # Import investigation records
        with open(
            investigations_path,
            "r",
            newline="",
            encoding="utf-8"
        ) as file:
            for row in csv.DictReader(file):
                existing = db.query(Investigation).filter_by(
                    investigation_id=row["investigation_id"]
                ).first()

                if existing:
                    continue

                db.add(Investigation(
                    investigation_id=row["investigation_id"],
                    alert_id=row["alert_id"],
                    transaction_id=int(row["transaction_id"]),
                    investigation_status=row["investigation_status"],
                    disposition=row["disposition"],
                    assigned_analyst=row["assigned_analyst"],
                    analyst_comments=row["analyst_comments"]
                ))

        db.commit()

        print("CSV data imported successfully!")
        print("Alerts in database:", db.query(Alert).count())
        print(
            "Investigations in database:",
            db.query(Investigation).count()
        )

    except Exception:
        db.rollback()
        raise

    finally:
        db.close()


if __name__ == "__main__":
    load_csv_data()
