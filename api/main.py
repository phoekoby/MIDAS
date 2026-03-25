"""
api/main.py -- FastAPI application for MIDAS
==============================================================

REST API for real-time Kubernetes anomaly detection inference.

Endpoints:
    POST /api/v1/score      Score telemetry windows for anomalies
    GET  /api/v1/alerts      Get recent alerts
    GET  /api/v1/drift/status  Drift detection status
    GET  /health             Liveness probe
    GET  /ready              Readiness probe
    GET  /docs               OpenAPI documentation (auto-generated)
    GET  /metrics            Prometheus metrics (if prometheus-client installed)

Usage:
    uvicorn api.main:app --host 0.0.0.0 --port 8000

Environment Variables:
    MODEL_DIR       Path to saved model artifacts (default: models/saved)
    MODEL_NAME      Model checkpoint name (default: attn_ae_deepsad)
    DEVICE          Inference device: cpu or cuda (default: cpu)
    LOG_LEVEL       Logging level (default: INFO)
"""

from __future__ import annotations

import logging
import os
import time
from contextlib import asynccontextmanager

from fastapi import FastAPI

# ---------------------------------------------------------------------------
# Global state (set during lifespan)
# ---------------------------------------------------------------------------
inference_service = None
drift_detector = None

_start_time = time.time()

logger = logging.getLogger("api")


# ---------------------------------------------------------------------------
# Lifespan: load model at startup, cleanup at shutdown
# ---------------------------------------------------------------------------
@asynccontextmanager
async def lifespan(app: FastAPI):
    """Load model and scaler on startup."""
    global inference_service, drift_detector

    model_dir = os.environ.get("MODEL_DIR", "models/saved")
    model_name = os.environ.get("MODEL_NAME", "attn_ae_deepsad")
    device = os.environ.get("DEVICE", "cpu")
    log_level = os.environ.get("LOG_LEVEL", "INFO")

    logging.basicConfig(level=getattr(logging, log_level, logging.INFO))

    logger.info(f"Loading model from {model_dir}/{model_name}.pt (device={device})...")

    try:
        from src.inference.inference_service import AnomalyInferenceService

        inference_service = AnomalyInferenceService.from_checkpoint(
            checkpoint_dir=model_dir,
            model_name=model_name,
            device=device,
        )
        logger.info("Model loaded successfully")
    except Exception as e:
        logger.error(f"Failed to load model: {e}")
        logger.warning("Service will start but scoring endpoints will return 503")

    # Initialize drift detector if baseline scores exist
    try:
        import numpy as np
        baseline_path = os.path.join(model_dir, "scores_val_normal.npy")
        if os.path.exists(baseline_path):
            from src.inference.drift_detector import DriftDetector
            baseline_scores = np.load(baseline_path)
            drift_detector = DriftDetector(baseline_scores)
            logger.info(f"Drift detector initialized with {len(baseline_scores)} baseline scores")
    except Exception as e:
        logger.warning(f"Drift detector not available: {e}")

    yield  # App is running

    # Shutdown
    logger.info("Shutting down inference service")
    inference_service = None
    drift_detector = None


# ---------------------------------------------------------------------------
# FastAPI app
# ---------------------------------------------------------------------------
app = FastAPI(
    title="MIDAS API",
    description=(
        "REST API for real-time Kubernetes security threat detection "
        "using multimodal deep learning. Scores telemetry windows from "
        "audit logs, application logs, metrics, and network flows."
    ),
    version="0.1.0",
    lifespan=lifespan,
)

# Register routes
from api.routes.health import router as health_router
from api.routes.scoring import router as scoring_router
from api.routes.drift import router as drift_router

app.include_router(health_router)
app.include_router(scoring_router)
app.include_router(drift_router)


# ---------------------------------------------------------------------------
# Prometheus metrics (optional, graceful if not installed)
# ---------------------------------------------------------------------------
try:
    from prometheus_client import Counter, Histogram, make_asgi_app

    REQUEST_COUNT = Counter(
        "inference_requests_total",
        "Total inference requests",
        ["endpoint", "status"],
    )
    LATENCY = Histogram(
        "inference_latency_seconds",
        "Inference latency in seconds",
        ["endpoint"],
        buckets=[0.01, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0],
    )
    ANOMALIES = Counter(
        "anomalies_detected_total",
        "Total anomalies detected",
        ["severity"],
    )

    # Mount Prometheus metrics endpoint
    metrics_app = make_asgi_app()
    app.mount("/metrics", metrics_app)

    logger.info("Prometheus metrics enabled at /metrics")
except ImportError:
    logger.info("prometheus-client not installed, /metrics endpoint disabled")


# ---------------------------------------------------------------------------
# Root endpoint
# ---------------------------------------------------------------------------
@app.get("/", include_in_schema=False)
async def root():
    return {
        "service": "MIDAS",
        "version": "0.1.0",
        "docs": "/docs",
        "health": "/health",
    }
