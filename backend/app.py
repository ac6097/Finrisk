"""FinRisk · 互联网信贷智能风险定价系统 - FastAPI backend.

Loads the trained model, preprocessing pipeline and probability calibrator once at startup, exposes
a single business endpoint (POST /api/pricing/predict) and serves the built Vue frontend.
"""
from __future__ import annotations

import logging
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from backend.schemas import HealthResponse, LoanApplication, PricingResponse
from backend.service import PricingService
from src.utils.io import project_path

logger = logging.getLogger("finrisk.api")
logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")

FRONTEND_DIST = project_path("frontend/dist")


@asynccontextmanager
async def lifespan(app: FastAPI):
    logger.info("loading model artefacts ...")
    app.state.service = PricingService()
    logger.info(
        "model ready: %s | calibration=%s",
        app.state.service.metadata["model_label"],
        app.state.service.metadata["calibration"]["label"],
    )
    yield
    logger.info("shutting down")


app = FastAPI(
    title="FinRisk API",
    description="互联网信贷智能风险定价系统：违约概率预测 + 预期损失 + 分期现金流定价",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173", "http://127.0.0.1:5173", "http://localhost:6666"],
    allow_methods=["GET", "POST"],
    allow_headers=["*"],
)


def _service(request: Request) -> PricingService:
    service = getattr(request.app.state, "service", None)
    if service is None:  # pragma: no cover - defensive
        raise HTTPException(status_code=503, detail="模型尚未加载完成")
    return service


@app.get("/api/health", response_model=HealthResponse)
def health(request: Request) -> HealthResponse:
    service = _service(request)
    return HealthResponse(
        status="ok",
        model=service.metadata["model_label"],
        calibration=service.metadata["calibration"]["label"],
    )


@app.post("/api/pricing/predict", response_model=PricingResponse)
def predict(payload: LoanApplication, request: Request) -> PricingResponse:
    service = _service(request)
    try:
        result = service.predict(payload.model_dump())
    except Exception as exc:  # pragma: no cover - defensive
        logger.exception("pricing failed")
        raise HTTPException(status_code=500, detail=f"定价计算失败：{exc}") from exc
    return PricingResponse(**result)


@app.exception_handler(ValueError)
async def value_error_handler(request: Request, exc: ValueError):  # pragma: no cover - defensive
    return JSONResponse(status_code=400, content={"detail": str(exc)})


if FRONTEND_DIST.exists():
    app.mount("/assets", StaticFiles(directory=FRONTEND_DIST / "assets"), name="assets")

    @app.get("/", include_in_schema=False)
    def index() -> FileResponse:
        return FileResponse(FRONTEND_DIST / "index.html")

    @app.get("/{path:path}", include_in_schema=False)
    def spa(path: str):
        candidate = (FRONTEND_DIST / path).resolve()
        try:
            candidate.relative_to(FRONTEND_DIST.resolve())
        except ValueError:
            raise HTTPException(status_code=404, detail="Not found")
        if candidate.is_file():
            return FileResponse(candidate)
        return FileResponse(FRONTEND_DIST / "index.html")
else:  # pragma: no cover - development without a built frontend

    @app.get("/", include_in_schema=False)
    def missing_frontend() -> dict:
        return {"message": "前端尚未构建，请在 frontend 目录执行 npm install && npm run build"}
