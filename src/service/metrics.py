"""Registro de métricas en formato de exposición Prometheus (v0.0.4)."""

from __future__ import annotations

import threading
from collections import defaultdict


class MetricsRegistry:
    """Almacena contadores, gauges y latencias sin dependencias externas."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._requests: dict[tuple[str, str], int] = defaultdict(int)
        self._errors: dict[tuple[str, str], int] = defaultdict(int)
        self._fallbacks: dict[tuple[str, str], int] = defaultdict(int)
        self._agent_runs: dict[str, int] = defaultdict(int)
        self._cb_states: dict[str, int] = {}
        self._latency_sum: dict[str, float] = defaultdict(float)
        self._latency_count: dict[str, int] = defaultdict(int)

    def inc_request(self, provider: str, status: str) -> None:
        with self._lock:
            self._requests[(provider, status)] += 1

    def inc_error(self, provider: str, reason: str) -> None:
        with self._lock:
            self._errors[(provider, reason)] += 1

    def inc_fallback(self, from_provider: str, to_provider: str) -> None:
        with self._lock:
            self._fallbacks[(from_provider, to_provider)] += 1

    def inc_agent_run(self, workflow: str) -> None:
        with self._lock:
            self._agent_runs[workflow] += 1

    def set_circuit_state(self, provider: str, state_code: int) -> None:
        with self._lock:
            self._cb_states[provider] = int(state_code)

    def observe_latency(self, provider: str, seconds: float) -> None:
        with self._lock:
            self._latency_sum[provider] += max(0.0, float(seconds))
            self._latency_count[provider] += 1

    def render_prometheus(self) -> str:
        """Renderiza métricas en texto plano compatible con Prometheus scrape."""
        lines: list[str] = []
        with self._lock:
            lines.append("# HELP llm_requests_total Total de peticiones procesadas por proveedor y estado.")
            lines.append("# TYPE llm_requests_total counter")
            for (prov, st), val in sorted(self._requests.items()):
                lines.append(f'llm_requests_total{{provider="{prov}",status="{st}"}} {val}')

            lines.append("# HELP llm_errors_total Total de errores por proveedor y motivo.")
            lines.append("# TYPE llm_errors_total counter")
            for (prov, reason), val in sorted(self._errors.items()):
                lines.append(f'llm_errors_total{{provider="{prov}",reason="{reason}"}} {val}')

            lines.append("# HELP llm_fallback_transitions_total Transiciones de fallback entre proveedores.")
            lines.append("# TYPE llm_fallback_transitions_total counter")
            for (src, dst), val in sorted(self._fallbacks.items()):
                lines.append(f'llm_fallback_transitions_total{{from_provider="{src}",to_provider="{dst}"}} {val}')

            lines.append("# HELP circuit_breaker_state Estado del circuit breaker (0=CLOSED, 1=HALF_OPEN, 2=OPEN).")
            lines.append("# TYPE circuit_breaker_state gauge")
            for prov, code in sorted(self._cb_states.items()):
                lines.append(f'circuit_breaker_state{{provider="{prov}"}} {code}')

            lines.append("# HELP llm_request_latency_seconds Suma y conteo de latencia por proveedor.")
            lines.append("# TYPE llm_request_latency_seconds summary")
            for prov in sorted(self._latency_count.keys()):
                lines.append(f'llm_request_latency_seconds_sum{{provider="{prov}"}} {self._latency_sum[prov]:.6f}')
                lines.append(f'llm_request_latency_seconds_count{{provider="{prov}"}} {self._latency_count[prov]}')

            lines.append("# HELP agent_swarm_runs_total Ejecuciones del enjambre científico multiescala.")
            lines.append("# TYPE agent_swarm_runs_total counter")
            for wf, val in sorted(self._agent_runs.items()):
                lines.append(f'agent_swarm_runs_total{{workflow="{wf}"}} {val}')

        return "\n".join(lines) + "\n"
