"""SQLAlchemy ORM Churn Telemetry Schema 044."""
from sqlalchemy import Column, String, Float, Boolean, DateTime, Integer
from sqlalchemy.dialects.postgresql import UUID
from datetime import datetime
import uuid

class ChurnTelemetryRecord044:
    __tablename__ = "churn_telemetry_044"

    id = Column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    customer_id = Column(String(100), nullable=False, index=True)
    tenure_months = Column(Integer, nullable=False, default=1)
    monthly_charges = Column(Float, nullable=False, default=49.99)
    total_charges = Column(Float, nullable=False, default=49.99)
    churn_probability = Column(Float, nullable=False, default=0.05)
    is_churned = Column(Boolean, nullable=False, default=False)
    risk_tier = Column(String(20), nullable=False, default="LOW")
    created_at = Column(DateTime, default=datetime.utcnow, nullable=False)
