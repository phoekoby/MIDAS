"""
api/routes/drift.py -- Drift detection endpoint
=================================================

GET /api/v1/drift/status — Current drift detection status
"""

from __future__ import annotations

from fastapi import APIRouter

from api.schemas import DriftStatus

router = APIRouter(prefix="/api/v1", tags=["drift"])


@router.get("/drift/status", response_model=DriftStatus)
async def drift_status():
    """Get current drift detection status.

    Reports whether the anomaly score distribution has shifted
    significantly from the calibration baseline, indicating that
    the model may need retraining.
    """
    from api.main import drift_detector

    if drift_detector is None:
        return DriftStatus(
            is_drifted=False,
            drift_score=0.0,
            n_windows_scored=0,
            message="Drift detector not initialized (no baseline scores)",
        )

    status = drift_detector.status()
    return DriftStatus(
        is_drifted=status.get("is_drifted", False),
        drift_score=round(status.get("drift_score", 0.0), 6),
        n_windows_scored=status.get("n_samples", 0),
        message=status.get("message", ""),
    )
