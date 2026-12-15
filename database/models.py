
from sqlalchemy import (
    Column,
    Integer,
    String,
    Float,
    Text
)

from database.database import Base


class Alert(Base):

    __tablename__ = "alerts"

    id = Column(Integer, primary_key=True, index=True)

    alert_id = Column(String, unique=True, index=True)

    transaction_id = Column(Integer, index=True)

    risk_score = Column(Float)

    risk_level = Column(String)

    priority = Column(Integer)

    alert_status = Column(String)


class Investigation(Base):

    __tablename__ = "investigations"

    id = Column(Integer, primary_key=True, index=True)

    investigation_id = Column(String, unique=True, index=True)

    alert_id = Column(String, index=True)

    transaction_id = Column(Integer)

    investigation_status = Column(String)

    disposition = Column(String)

    assigned_analyst = Column(String)

    analyst_comments = Column(Text)
