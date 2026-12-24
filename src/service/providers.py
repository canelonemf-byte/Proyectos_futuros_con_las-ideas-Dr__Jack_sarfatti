"""Proveedores LLM y adaptador modular AGsGPT-LoRA con cadena de fallback."""

from __future__ import annotations

import os
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass
from pathlib import Path

import httpx

from service.circuit_breaker import CircuitBreaker, CircuitBreakerConfig
from service.metrics import MetricsRegistry


class ProviderUnavailableError(RuntimeError):
    """Error controlado cuando un proveedor no está configurado o falla."""


@dataclass
class GenerationResult:
    provider: str
    model: str
    output: str
    mode: str
    latency_s: float


class BaseProvider(ABC):
    name: str
    model: str

    @abstractmethod
    def generate(self, prompt: str, max_tokens: int = 512) -> str:
        """Genera una respuesta o lanza ProviderUnavailableError si falla."""


class AGsGPTLoRAProvider(BaseProvider):
    """Adaptador modular para AGsGPT + pesos LoRA locales [NO_CONFIRMADO en entorno sin pesos]."""

    def __init__(
        self,
        base_model_path: str | None = None,
        lora_adapter_path: str | None = None,
    ) -> None:
        self.name = "agsgpt_lora"
        self.base_model_path = base_model_path or os.getenv("AGSGPT_MODEL_PATH", "NO_CONFIRMADO")
        self.lora_adapter_path = lora_adapter_path or os.getenv("AGSGPT_LORA_ADAPTER_PATH", "NO_CONFIRMADO")
        self.model = f"AGsGPT-LoRA({self.lora_adapter_path})"

    def is_configured(self) -> bool:
        if self.base_model_path == "NO_CONFIRMADO" or self.lora_adapter_path == "NO_CONFIRMADO":
            return False
        return Path(self.base_model_path).exists() and Path(self.lora_adapter_path).exists()

    def generate(self, prompt: str, max_tokens: int = 512) -> str:
        if not self.is_configured():
            raise ProviderUnavailableError(
                "AGsGPT-LoRA no configurado o ruta de pesos inexistente (NO_CONFIRMADO)."
            )
        raise ProviderUnavailableError(
            "Carga directa de pesos PyTorch/PEFT delegada al runtime local de AGs-Core."
        )


class OpenAIProvider(BaseProvider):
    """Conector HTTP estándar para la API de OpenAI."""

    def __init__(self, api_key: str | None = None, model: str | None = None, timeout_s: float = 15.0) -> None:
        self.name = "openai"
        self.api_key = api_key or os.getenv("OPENAI_API_KEY", "")
        self.model = model or os.getenv("OPENAI_MODEL", "gpt-4o-mini")
        self.timeout_s = timeout_s

    def generate(self, prompt: str, max_tokens: int = 512) -> str:
        if not self.api_key:
            raise ProviderUnavailableError("OPENAI_API_KEY no definida.")
        try:
            resp = httpx.post(
                "https://api.openai.com/v1/chat/completions",
                headers={"Authorization": f"Bearer {self.api_key}", "Content-Type": "application/json"},
                json={
                    "model": self.model,
                    "messages": [{"role": "user", "content": prompt}],
                    "max_tokens": max_tokens,
                },
                timeout=self.timeout_s,
            )
            resp.raise_for_status()
            data = resp.json()
            return str(data["choices"][0]["message"]["content"])
        except Exception as exc:
            raise ProviderUnavailableError(f"Error OpenAI: {exc}") from exc


class AnthropicProvider(BaseProvider):
    """Conector HTTP estándar para la API de Anthropic."""

    def __init__(self, api_key: str | None = None, model: str | None = None, timeout_s: float = 15.0) -> None:
        self.name = "anthropic"
        self.api_key = api_key or os.getenv("ANTHROPIC_API_KEY", "")
        self.model = model or os.getenv("ANTHROPIC_MODEL", "claude-3-5-sonnet-latest")
        self.timeout_s = timeout_s

    def generate(self, prompt: str, max_tokens: int = 512) -> str:
        if not self.api_key:
            raise ProviderUnavailableError("ANTHROPIC_API_KEY no definida.")
        try:
            resp = httpx.post(
                "https://api.anthropic.com/v1/messages",
                headers={
                    "x-api-key": self.api_key,
                    "anthropic-version": "2023-06-01",
                    "content-type": "application/json",
                },
                json={
                    "model": self.model,
                    "max_tokens": max_tokens,
                    "messages": [{"role": "user", "content": prompt}],
                },
                timeout=self.timeout_s,
            )
            resp.raise_for_status()
            data = resp.json()
            return str(data["content"][0]["text"])
        except Exception as exc:
            raise ProviderUnavailableError(f"Error Anthropic: {exc}") from exc


class LocalSimulatorProvider(BaseProvider):
    """Proveedor determinista de respaldo en modo simulación sin red ni claves."""

    def __init__(self) -> None:
        self.name = "local_simulator"
        self.model = "multiscale-sim-v1"

    def generate(self, prompt: str, max_tokens: int = 512) -> str:
        snippet = prompt.strip().replace("\n", " ")[:160]
        return f"[MODO SIMULADOR] Solicitud procesada sin LLM externo: {snippet}"


class FallbackRouter:
    """Enrutador resiliente con circuit breaker por proveedor y métricas Prometheus."""

    def __init__(
        self,
        providers: list[BaseProvider],
        metrics: MetricsRegistry | None = None,
        cb_config: CircuitBreakerConfig | None = None,
    ) -> None:
        if not providers:
            raise ValueError("Se requiere al menos un proveedor en la cadena.")
        self.providers = providers
        self.metrics = metrics or MetricsRegistry()
        self.breakers: dict[str, CircuitBreaker] = {}
        for p in providers:
            cb = CircuitBreaker(p.name, config=cb_config)
            self.breakers[p.name] = cb
            self.metrics.set_circuit_state(p.name, int(cb.state))

    def generate_with_fallback(self, prompt: str, max_tokens: int = 512) -> GenerationResult:
        errors: list[str] = []
        previous_failed: str | None = None

        for provider in self.providers:
            breaker = self.breakers[provider.name]
            if not breaker.allow_request():
                self.metrics.set_circuit_state(provider.name, int(breaker.state))
                self.metrics.inc_error(provider.name, "circuit_open")
                errors.append(f"{provider.name}: circuit_open")
                if previous_failed is None:
                    previous_failed = provider.name
                continue

            if previous_failed is not None:
                self.metrics.inc_fallback(previous_failed, provider.name)

            t0 = time.perf_counter()
            try:
                text = provider.generate(prompt, max_tokens=max_tokens)
                dt = time.perf_counter() - t0
                breaker.record_success()
                self.metrics.set_circuit_state(provider.name, int(breaker.state))
                self.metrics.inc_request(provider.name, "success")
                self.metrics.observe_latency(provider.name, dt)
                mode = "simulator" if provider.name == "local_simulator" else "live"
                return GenerationResult(
                    provider=provider.name,
                    model=provider.model,
                    output=text,
                    mode=mode,
                    latency_s=dt,
                )
            except Exception as exc:
                dt = time.perf_counter() - t0
                new_state = breaker.record_failure()
                self.metrics.set_circuit_state(provider.name, int(new_state))
                self.metrics.inc_request(provider.name, "error")
                self.metrics.inc_error(provider.name, "provider_error")
                self.metrics.observe_latency(provider.name, dt)
                errors.append(f"{provider.name}: {exc}")
                previous_failed = provider.name

        raise ProviderUnavailableError("Todos los proveedores fallaron: " + " | ".join(errors))
