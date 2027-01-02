"""Pruebas de dispersión espectral, cotas experimentales (MICROSCOPE/PVLAS), circuit breaker y FastAPI."""

from __future__ import annotations

import unittest

import numpy as np
from fastapi.testclient import TestClient

from chem_bio_meta.spectral_and_bounds import (
    calibrate_enz_parameters,
    check_microscope_wep_compatibility,
    complex_refractive_index_and_phase_velocity,
    drude_lorentz_metamaterial_sweep,
    drude_lorentz_permittivity,
    evaluate_pvlas_birefringence_test,
    log_periodic_spectral_check,
)
from service.api import create_app
from service.circuit_breaker import CircuitBreaker, CircuitBreakerConfig, CircuitState
from service.providers import (
    BaseProvider,
    FallbackRouter,
    LocalSimulatorProvider,
    ProviderUnavailableError,
)


class _AlwaysFailProvider(BaseProvider):
    def __init__(self, name: str) -> None:
        self.name = name
        self.model = "failing-mock"

    def generate(self, prompt: str, max_tokens: int = 512) -> str:
        raise ProviderUnavailableError(f"Fallo simulado en {self.name}")


class TestSpectralAndService(unittest.TestCase):
    def test_drude_lorentz_causality_and_phase_velocity(self) -> None:
        omega = np.array([1.0e14, 1.2e15, 3.0e15], dtype=np.float64)
        eps = drude_lorentz_permittivity(
            omega_rad_s=omega,
            eps_inf=2.25,
            omega_p_rad_s=1.0e15,
            gamma_d_rad_s=1.0e13,
            oscillators=[(0.4, 2.0e15, 5.0e13)],
        )
        self.assertTrue(np.all(np.imag(eps) >= 0.0))
        n_complex, v_ph = complex_refractive_index_and_phase_velocity(eps)
        self.assertTrue(np.all(np.imag(n_complex) >= 0.0))
        self.assertTrue(np.all(np.isfinite(v_ph)))

    def test_metamaterial_sweep_passivity_and_pvlas_bounds(self) -> None:
        freqs = np.linspace(1.0e13, 3.0e14, 32)
        sweep = drude_lorentz_metamaterial_sweep(freqs_hz=freqs)
        self.assertEqual(sweep["n_points"], 32)
        self.assertTrue(sweep["passive_causal"])
        self.assertGreaterEqual(sweep["max_absorption_m_inv"], 0.0)

        pvlas_low = evaluate_pvlas_birefringence_test(
            delta_theta_qed_rad=1.0e-11,
            epsilon_duccion=1.0e-9,
            measured_relative_uncertainty=1.0e-3,
        )
        self.assertFalse(pvlas_low["resolvable_5sigma"])
        self.assertEqual(pvlas_low["status"], "NO_RESOLUBLE_BAJO_SENSIBILIDAD_ACTUAL")

        pvlas_high = evaluate_pvlas_birefringence_test(
            delta_theta_qed_rad=1.0e-11,
            epsilon_duccion=1.0e-9,
            measured_relative_uncertainty=1.0e-10,
        )
        self.assertTrue(pvlas_high["resolvable_5sigma"])
        self.assertEqual(pvlas_high["status"], "RESOLUBLE_A_5SIGMA")

    def test_microscope_wep_bounds_and_spectral_fft(self) -> None:
        ok_res = check_microscope_wep_compatibility(1.0e-16)
        bad_res = check_microscope_wep_compatibility(1.0e-12)
        self.assertTrue(ok_res["compatible_with_experiment"])
        self.assertFalse(bad_res["compatible_with_experiment"])

        fs = 1024.0
        t = np.arange(0, 1.0, 1.0 / fs)
        sig = np.sin(2.0 * np.pi * 64.0 * t)
        spec = log_periodic_spectral_check(sig, sample_rate_hz=fs)
        self.assertAlmostEqual(spec["dominant_freq_hz"], 64.0, delta=2.0)
        self.assertGreater(spec["spectral_peak_ratio"], 0.5)

    def test_circuit_breaker_lifecycle(self) -> None:
        now = [0.0]
        cb = CircuitBreaker(
            "openai",
            config=CircuitBreakerConfig(failure_threshold=2, recovery_timeout_s=10.0),
            clock=lambda: now[0],
        )
        self.assertEqual(cb.state, CircuitState.CLOSED)
        self.assertTrue(cb.allow_request())

        cb.record_failure()
        self.assertEqual(cb.state, CircuitState.CLOSED)
        cb.record_failure()
        self.assertEqual(cb.state, CircuitState.OPEN)
        self.assertFalse(cb.allow_request())

        now[0] = 11.0
        self.assertEqual(cb.state, CircuitState.HALF_OPEN)
        self.assertTrue(cb.allow_request())
        cb.record_success()
        self.assertEqual(cb.state, CircuitState.CLOSED)

    def test_fastapi_health_fallback_metrics_agents_pvlas_and_sweep(self) -> None:
        router = FallbackRouter(
            providers=[
                _AlwaysFailProvider("agsgpt_lora"),
                _AlwaysFailProvider("openai"),
                LocalSimulatorProvider(),
            ],
            cb_config=CircuitBreakerConfig(failure_threshold=2, recovery_timeout_s=30.0),
        )
        client = TestClient(create_app(router=router))

        health = client.get("/health")
        self.assertEqual(health.status_code, 200)
        self.assertEqual(health.json()["status"], "ok")
        self.assertEqual(health.json()["version"], "0.5.0")

        r1 = client.post("/v1/generate", json={"prompt": "Verificar fallback multiescala"})
        r2 = client.post("/v1/generate", json={"prompt": "Segunda llamada abre circuito"})
        self.assertEqual(r1.status_code, 200)
        self.assertEqual(r2.status_code, 200)
        self.assertEqual(r1.json()["provider"], "local_simulator")
        self.assertEqual(router.breakers["openai"].state, CircuitState.OPEN)

        agents_resp = client.post("/v1/agents/run", json={})
        self.assertEqual(agents_resp.status_code, 200)
        payload = agents_resp.json()
        self.assertTrue(payload["agents"]["ORQ-01"]["audit_ok"])
        self.assertTrue(payload["agents"]["CHEMBIO-03"]["mass_conserved"])
        self.assertTrue(payload["agents"]["ALGMATH-04"]["converged"])
        self.assertEqual(payload["agents"]["BOT-GITHUB-05"]["precommit_status"], "PASS")

        pvlas_resp = client.post(
            "/v1/bounds/pvlas",
            json={"delta_theta_qed_rad": 1.0e-11, "epsilon_duccion": 1.0e-9, "measured_relative_uncertainty": 1.0e-3},
        )
        self.assertEqual(pvlas_resp.status_code, 200)
        self.assertFalse(pvlas_resp.json()["resolvable_5sigma"])

        sweep_resp = client.post(
            "/v1/metamaterials/sweep",
            json={"freq_min_hz": 1.0e13, "freq_max_hz": 3.0e14, "n_points": 16},
        )
        self.assertEqual(sweep_resp.status_code, 200)
        self.assertTrue(sweep_resp.json()["passive_causal"])

        metrics_resp = client.get("/metrics")
        self.assertEqual(metrics_resp.status_code, 200)
        text = metrics_resp.text
        self.assertIn("llm_requests_total", text)
        self.assertIn('circuit_breaker_state{provider="openai"} 2', text)
        self.assertIn('agent_swarm_runs_total{workflow="pvlas_bounds_check"} 1', text)
        self.assertIn('agent_swarm_runs_total{workflow="metamaterial_sweep"} 1', text)


    def test_calibrate_enz_parameters_and_endpoint(self) -> None:
        cal = calibrate_enz_parameters(target_freq_hz=1.934e14, eps_inf=2.25, loss_ratio=0.01)
        self.assertTrue(cal["passive_causal"])
        self.assertAlmostEqual(cal["eps_real_at_target"], 0.0, places=9)
        self.assertGreater(cal["v_ph_over_c_at_target"], 1.0)

        client = TestClient(create_app())
        resp = client.post(
            "/v1/metamaterials/calibrate-enz",
            json={"target_freq_hz": 1.934e14, "eps_inf": 2.25, "loss_ratio": 0.01},
        )
        self.assertEqual(resp.status_code, 200)
        body = resp.json()
        self.assertAlmostEqual(body["eps_real_at_target"], 0.0, places=9)
        self.assertEqual(body["evidence_level"], "MODELO_CALIBRACION_ENZ")

if __name__ == "__main__":
    unittest.main()
