"""Circuit breaker independiente por proveedor [MODELO de ingeniería]."""

from __future__ import annotations

import threading
import time
from dataclasses import dataclass
from enum import IntEnum


class CircuitState(IntEnum):
    """Estados estándar mapeados a valores numéricos para Prometheus."""

    CLOSED = 0
    HALF_OPEN = 1
    OPEN = 2


@dataclass
class CircuitBreakerConfig:
    failure_threshold: int = 3
    recovery_timeout_s: float = 30.0
    half_open_max_calls: int = 1


class CircuitBreaker:
    """Protege llamadas a proveedores externos aislando fallos repetidos."""

    def __init__(
        self,
        name: str,
        config: CircuitBreakerConfig | None = None,
        clock=time.monotonic,
    ) -> None:
        self.name = name
        self.config = config or CircuitBreakerConfig()
        self._clock = clock
        self._lock = threading.Lock()
        self._state = CircuitState.CLOSED
        self._failure_count = 0
        self._opened_at: float | None = None
        self._half_open_calls = 0

    @property
    def state(self) -> CircuitState:
        with self._lock:
            self._maybe_transition_to_half_open()
            return self._state

    def _maybe_transition_to_half_open(self) -> None:
        if (
            self._state == CircuitState.OPEN
            and self._opened_at is not None
            and (self._clock() - self._opened_at) >= self.config.recovery_timeout_s
        ):
            self._state = CircuitState.HALF_OPEN
            self._half_open_calls = 0

    def allow_request(self) -> bool:
        """Indica si se permite enviar una petición al proveedor."""
        with self._lock:
            self._maybe_transition_to_half_open()
            if self._state == CircuitState.CLOSED:
                return True
            if self._state == CircuitState.HALF_OPEN:
                if self._half_open_calls < self.config.half_open_max_calls:
                    self._half_open_calls += 1
                    return True
                return False
            return False

    def record_success(self) -> None:
        """Restablece el circuito a CLOSED tras una respuesta válida."""
        with self._lock:
            self._state = CircuitState.CLOSED
            self._failure_count = 0
            self._opened_at = None
            self._half_open_calls = 0

    def record_failure(self) -> CircuitState:
        """Registra un fallo y abre el circuito si se alcanza el umbral."""
        with self._lock:
            if self._state == CircuitState.HALF_OPEN:
                self._state = CircuitState.OPEN
                self._opened_at = self._clock()
                self._half_open_calls = 0
                return self._state

            self._failure_count += 1
            if self._failure_count >= self.config.failure_threshold:
                self._state = CircuitState.OPEN
                self._opened_at = self._clock()
            return self._state

    def snapshot(self) -> dict[str, object]:
        st = self.state
        return {
            "provider": self.name,
            "state": st.name,
            "state_code": int(st),
            "failure_count": self._failure_count,
        }
