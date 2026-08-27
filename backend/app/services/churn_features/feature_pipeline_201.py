"""Customer Churn Feature Engineering & Aggregation Pipeline 201."""
import logging
from typing import Dict, Any, List, Optional
from datetime import datetime
import numpy as np

logger = logging.getLogger("churn.features.pipeline.201")

class ChurnFeaturePipeline201:
    """Extracts rolling window engagement trends, support velocity, and payment risk indices."""
    
    def __init__(self, partition_key: str = "feature_group_201", lookback_days: int = 90):
        self.partition_key = partition_key
        self.lookback_days = lookback_days
        self.transformed_cache: Dict[str, Dict[str, Any]] = {}

    def extract_behavioral_signals(self, customer_id: str, raw_events: List[Dict[str, Any]]) -> Dict[str, float]:
        if not raw_events:
            return {"login_frequency": 0.0, "support_tickets_30d": 0.0, "risk_score": 0.85}
            
        total_logins = sum(1 for e in raw_events if e.get("type") == "LOGIN")
        ticket_count = sum(1 for e in raw_events if e.get("type") == "SUPPORT_TICKET")
        invoice_fails = sum(1 for e in raw_events if e.get("type") == "PAYMENT_FAILED")
        
        usage_decay = max(0.0, 1.0 - (total_logins / float(self.lookback_days)))
        computed_risk = float(np.clip(0.15 * ticket_count + 0.35 * invoice_fails + 0.5 * usage_decay, 0.0, 1.0))
        
        feature_vector = {
            "customer_id": customer_id,
            "login_frequency": float(total_logins / float(self.lookback_days)),
            "support_velocity_30d": float(ticket_count),
            "payment_failure_count": float(invoice_fails),
            "usage_decay_rate": float(usage_decay),
            "churn_risk_index": round(computed_risk, 4),
            "pipeline_partition": self.partition_key,
            "extracted_at": datetime.utcnow().isoformat()
        }
        self.transformed_cache[customer_id] = feature_vector
        return feature_vector

    def get_latest_features(self, customer_id: str) -> Optional[Dict[str, Any]]:
        return self.transformed_cache.get(customer_id)
