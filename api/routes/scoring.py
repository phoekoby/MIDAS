"""
api/routes/scoring.py -- Scoring and alerting endpoints
========================================================

POST /api/v1/score   — Score feature windows, return anomaly scores + alerts
GET  /api/v1/alerts  — Get recent alerts (from in-memory buffer)
"""

from __future__ import annotations

import logging
from collections import deque

import pandas as pd
from fastapi import APIRouter, HTTPException

from api.schemas import (
    AlertItem,
    AlertsResponse,
    ScoringRequest,
    ScoringResponse,
    WindowScore,
)

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api/v1", tags=["scoring"])

# In-memory alert buffer (last 1000 alerts)
_alert_buffer: deque[AlertItem] = deque(maxlen=1000)


def _get_service():
    """Get the inference service from app state (set during lifespan)."""
    from api.main import inference_service

    if inference_service is None:
        raise HTTPException(status_code=503, detail="Model not loaded yet")
    return inference_service


@router.post("/score", response_model=ScoringResponse)
async def score_windows(request: ScoringRequest):
    """Score one or more telemetry feature windows for anomalies.

    Returns anomaly scores, per-modality attention weights, and dominant modality
    for each window. Windows with score > threshold are flagged as anomalous.
    """
    service = _get_service()

    # Convert Pydantic models to DataFrame
    records = [w.model_dump() for w in request.windows]
    df = pd.DataFrame(records)

    try:
        df_scored = service.score_dataframe(df)
    except Exception as e:
        logger.error(f"Scoring failed: {e}")
        raise HTTPException(status_code=500, detail=f"Scoring error: {str(e)}")

    # Build response
    results = []
    for _, row in df_scored.iterrows():
        ws = WindowScore(
            entity_namespace=str(row.get("entity_namespace", "")),
            window_start=str(row.get("window_start", "")),
            anomaly_score=float(row.get("anomaly_score", 0)),
            is_anomaly=bool(row.get("is_anomaly", False)),
            dominant_modality=str(row.get("dominant_modality", "unknown")),
            attn_audit=float(row.get("attn_audit", 0)),
            attn_logs=float(row.get("attn_logs", 0)),
            attn_metrics=float(row.get("attn_metrics", 0)),
            attn_network=float(row.get("attn_network", 0)),
            score_audit=float(row.get("score_audit", 0)),
            score_logs=float(row.get("score_logs", 0)),
            score_metrics=float(row.get("score_metrics", 0)),
            score_network=float(row.get("score_network", 0)),
        )
        results.append(ws)

    n_anomalies = sum(1 for r in results if r.is_anomaly)

    # Buffer anomalous windows as alerts
    if n_anomalies > 0:
        alerts = service.get_alerts(df_scored)
        for alert_dict in alerts:
            alert = AlertItem(
                entity_namespace=alert_dict.get("namespace", ""),
                window_start=alert_dict.get("window_start", ""),
                anomaly_score=alert_dict.get("score", 0),
                severity=alert_dict.get("severity", "MEDIUM"),
                dominant_modality=alert_dict.get("dominant_modality", "unknown"),
                classification=alert_dict.get("classification", "unknown"),
                top_features=alert_dict.get("top_features", [])[:5],
            )
            _alert_buffer.append(alert)

    return ScoringResponse(
        results=results,
        n_windows=len(results),
        n_anomalies=n_anomalies,
    )


@router.get("/alerts", response_model=AlertsResponse)
async def get_alerts(limit: int = 50, offset: int = 0):
    """Get recent alerts from the in-memory buffer.

    Alerts are stored for the lifetime of the service (max 1000).
    """
    alerts_list = list(_alert_buffer)
    # Most recent first
    alerts_list.reverse()
    page = alerts_list[offset: offset + limit]

    return AlertsResponse(
        alerts=page,
        total=len(alerts_list),
    )
