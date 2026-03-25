"""
api/routes/health.py -- Health check and readiness endpoints
=============================================================

GET /health  — Liveness probe (always 200 if process is alive)
GET /ready   — Readiness probe (200 only if model is loaded)
"""

from __future__ import annotations

import time

from fastapi import APIRouter

from api.schemas import HealthResponse

router = APIRouter(tags=["health"])

_start_time = time.time()


@router.get("/health", response_model=HealthResponse)
async def liveness():
    """Liveness probe: returns 200 if the service process is alive."""
    return HealthResponse(
        status="ok",
        uptime_seconds=round(time.time() - _start_time, 1),
    )


@router.get("/ready", response_model=HealthResponse)
async def readiness():
    """Readiness probe: returns 200 only if the model is loaded and ready."""
    from api.main import inference_service

    model_loaded = inference_service is not None

    return HealthResponse(
        status="ready" if model_loaded else "not_ready",
        model_loaded=model_loaded,
        model_name="AttentionFusionAutoencoder" if model_loaded else "",
        device=inference_service.device if model_loaded else "n/a",
        uptime_seconds=round(time.time() - _start_time, 1),
    )
