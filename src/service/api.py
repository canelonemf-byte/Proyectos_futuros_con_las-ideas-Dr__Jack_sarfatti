"""Aplicación FastAPI con fallback LLM, circuit breaker, /health, /metrics y enjambre."""

from __future__ import annotations

import os

from fastapi import FastAPI, HTTPException, Response
from pydantic import BaseModel, Field

from service.agent_swarm import run_multiscale_swarm_pipeline
from service.metrics import MetricsRegistry
from service.providers import (
    AGsGPTLoRAProvider,
    AnthropicProvider,
    FallbackRouter,
    LocalSimulatorProvider,
    OpenAIProvider,
    ProviderUnavailableError,
)


class GenerateRequest(BaseModel):
    prompt: str = Field(..., min_length=1, max_length=8000)
    max_tokens: int = Field(default=512, ge=16, le=4096)


class SwarmRequest(BaseModel):
    wavelength_m: float = Field(default=1.55e-6, gt=0.0)
    q_factor: float = Field(default=1.0e4, gt=0.0)
    v_eff_m3: float = Field(default=1.0e-18, gt=0.0)
    psi_fractal: float = Field(default=1.61803398875, gt=0.0)
    f_purcell_target: float | None = Field(default=None, gt=0.0)
    predicted_wep_eta: float = Field(default=0.0, ge=0.0)


def create_app(router: FallbackRouter | None = None) -> FastAPI:
    metrics = router.metrics if router is not None else MetricsRegistry()
    active_router = router or FallbackRouter(
        providers=[
            AGsGPTLoRAProvider(),
            OpenAIProvider(),
            AnthropicProvider(),
            LocalSimulatorProvider(),
        ],
        metrics=metrics,
    )

    application = FastAPI(
        title="Proyecto Cuántico-Multiescala API",
        version="0.2.0",
        description="Servicio FastAPI con fallback, circuit breaker, métricas Prometheus y enjambre multiescala.",
    )
    application.state.router = active_router
    application.state.metrics = metrics

    @application.get("/health")
    def health() -> dict[str, object]:
        breakers = {name: cb.snapshot() for name, cb in active_router.breakers.items()}
        return {
            "status": "ok",
            "quantum_backend_mode": os.getenv("QUANTUM_BACKEND_MODE", "simulator"),
            "providers": breakers,
        }

    @application.get("/metrics")
    def prometheus_metrics() -> Response:
        body = metrics.render_prometheus()
        return Response(content=body, media_type="text/plain; version=0.0.4")

    @application.post("/v1/generate")
    def generate(req: GenerateRequest) -> dict[str, object]:
        try:
            res = active_router.generate_with_fallback(req.prompt, max_tokens=req.max_tokens)
            return {
                "provider": res.provider,
                "model": res.model,
                "mode": res.mode,
                "latency_s": round(res.latency_s, 6),
                "output": res.output,
            }
        except ProviderUnavailableError as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc

    @application.post("/v1/agents/run")
    def run_agents(req: SwarmRequest) -> dict[str, object]:
        metrics.inc_agent_run("multiscale_swarm")
        return run_multiscale_swarm_pipeline(
            wavelength_m=req.wavelength_m,
            q_factor=req.q_factor,
            v_eff_m3=req.v_eff_m3,
            psi_fractal=req.psi_fractal,
            f_purcell_target=req.f_purcell_target,
            predicted_wep_eta=req.predicted_wep_eta,
        )

    return application


app = create_app()
