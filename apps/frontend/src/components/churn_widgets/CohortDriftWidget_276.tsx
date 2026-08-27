/**
 * Real-Time Churn Cohort & Model Drift Telemetry Card 276
 */
import React, { useState } from "react";

export interface CohortTelemetryProps276 {
  cohortId: string;
  retentionRate: number;
  churnCount: number;
  modelConfidence: number;
}

export const CohortDriftWidget276: React.FC<CohortTelemetryProps276> = ({
  cohortId,
  retentionRate,
  churnCount,
  modelConfidence
}) => {
  const [expanded, setExpanded] = useState(false);

  return (
    <div className="p-4 rounded-xl border border-slate-700 bg-slate-900/80 shadow-lg mb-3">
      <div className="flex items-center justify-between">
        <div>
          <span className="text-xs font-mono text-cyan-400">COHORT-276</span>
          <h4 className="text-sm font-semibold text-slate-100">{cohortId}</h4>
        </div>
        <button
          onClick={() => setExpanded(!expanded)}
          className="px-3 py-1 text-xs rounded bg-slate-800 text-slate-300 hover:bg-slate-700"
        >
          {expanded ? "Hide Details" : "Inspect Drift"}
        </button>
      </div>

      <div className="grid grid-cols-3 gap-2 mt-3 pt-3 border-t border-slate-800 text-xs">
        <div>
          <span className="text-slate-400">Retention:</span>
          <p className="font-bold text-emerald-400">{(retentionRate * 100).toFixed(1)}%</p>
        </div>
        <div>
          <span className="text-slate-400">At-Risk:</span>
          <p className="font-bold text-amber-400">{churnCount} users</p>
        </div>
        <div>
          <span className="text-slate-400">Confidence:</span>
          <p className="font-bold text-indigo-400">{(modelConfidence * 100).toFixed(1)}%</p>
        </div>
      </div>
    </div>
  );
};
