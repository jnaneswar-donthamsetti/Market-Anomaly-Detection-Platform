
from typing import Literal, Optional

from fastapi import FastAPI, Depends, HTTPException
from pydantic import BaseModel, Field
from sqlalchemy.orm import Session

from database.database import Base, engine, get_db
from database.models import Alert, Investigation


Base.metadata.create_all(bind=engine)

app = FastAPI(
    title="Market Anomaly Detection API",
    description="API for market alerts and investigations",
    version="1.0.0"
)


class InvestigationUpdate(BaseModel):
    disposition: Literal[
        "CONFIRMED_ANOMALY",
        "FALSE_POSITIVE",
        "NEEDS_REVIEW",
        "ESCALATED"
    ]

    analyst_comments: Optional[str] = None

    assigned_analyst: Optional[str] = None


@app.get("/")
def home():
    return {
        "message": "Market Anomaly Detection API is running"
    }


@app.get("/alerts")
def get_alerts(db: Session = Depends(get_db)):

    alerts = db.query(Alert).order_by(
        Alert.priority.asc(),
        Alert.risk_score.desc()
    ).all()

    return alerts


@app.get("/alerts/{alert_id}")
def get_alert(alert_id: str, db: Session = Depends(get_db)):

    alert = db.query(Alert).filter_by(
        alert_id=alert_id
    ).first()

    if alert is None:
        raise HTTPException(
            status_code=404,
            detail="Alert not found"
        )

    return alert


@app.get("/investigations")
def get_investigations(db: Session = Depends(get_db)):

    return db.query(Investigation).all()


@app.patch("/investigations/{investigation_id}")
def update_investigation(
    investigation_id: str,
    update: InvestigationUpdate,
    db: Session = Depends(get_db)
):

    investigation = db.query(Investigation).filter_by(
        investigation_id=investigation_id
    ).first()

    if investigation is None:
        raise HTTPException(
            status_code=404,
            detail="Investigation not found"
        )

    investigation.disposition = update.disposition
    investigation.investigation_status = "REVIEWED"

    if update.analyst_comments is not None:
        investigation.analyst_comments = update.analyst_comments

    if update.assigned_analyst is not None:
        investigation.assigned_analyst = update.assigned_analyst

    db.commit()
    db.refresh(investigation)

    return {
        "message": "Investigation updated successfully",
        "investigation_id": investigation.investigation_id,
        "disposition": investigation.disposition,
        "status": investigation.investigation_status
    }


@app.get("/dashboard/summary")
def dashboard_summary(db: Session = Depends(get_db)):

    return {
        "total_alerts": db.query(Alert).count(),
        "total_investigations": db.query(Investigation).count(),
        "pending_investigations": db.query(Investigation).filter_by(
            investigation_status="PENDING"
        ).count(),
        "reviewed_investigations": db.query(Investigation).filter_by(
            investigation_status="REVIEWED"
        ).count()
    }
