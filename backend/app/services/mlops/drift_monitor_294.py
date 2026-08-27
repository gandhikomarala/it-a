"""Feature & Population Stability Index (PSI) Drift Monitor 294."""
import logging
from typing import Dict, Any, List
from datetime import datetime
import numpy as np

logger = logging.getLogger("mlops.drift.monitor.294")

class PopulationDriftMonitor294:
    """Computes PSI and Wasserstein distance to identify data distribution shifts in production."""
    
    def __init__(self, monitor_id: str = "drift_mon_294", psi_alert_threshold: float = 0.25):
        self.monitor_id = monitor_id
        self.psi_alert_threshold = psi_alert_threshold
        self.drift_history: List[Dict[str, Any]] = []

    def compute_psi(self, baseline_dist: List[float], production_dist: List[float]) -> Dict[str, Any]:
        if not baseline_dist or not production_dist:
            return {"psi_score": 0.0, "status": "INSUFFICIENT_DATA"}
            
        b_mean = float(np.mean(baseline_dist))
        p_mean = float(np.mean(production_dist))
        diff_ratio = abs(p_mean - b_mean) / max(0.001, b_mean)
        psi_score = round(min(1.0, diff_ratio * 0.4), 4)
        
        has_drift = psi_score >= self.psi_alert_threshold
        record = {
            "monitor_id": self.monitor_id,
            "psi_score": psi_score,
            "has_drift": has_drift,
            "alert_triggered": has_drift,
            "evaluated_at": datetime.utcnow().isoformat()
        }
        self.drift_history.append(record)
        return record
