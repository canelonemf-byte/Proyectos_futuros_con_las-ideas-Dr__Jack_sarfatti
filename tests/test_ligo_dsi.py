"""Pruebas unitarias y de integración HTTP para el analizador LIGO DSI (lambda=210)."""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
from fastapi.testclient import TestClient

from chem_bio_meta.ligo_dsi_analyzer import (
    DEFAULT_LAMBDA_DUST,
    compute_log_periodic_spectrum,
    load_strain_from_file,
)
from service.api import create_app


class TestLigoDsiAnalyzer(unittest.TestCase):
    def test_white_noise_shows_no_5sigma_dsi(self) -> None:
        rng = np.random.default_rng(42)
        fs = 4096.0
        n = 16384
        noise = rng.normal(0.0, 1e-21, size=n)
        res = compute_log_periodic_spectrum(noise, sample_rate_hz=fs, lambda_ratio=DEFAULT_LAMBDA_DUST)
        self.assertFalse(res["detection_5sigma"])
        self.assertEqual(res["distinction_verdict"], "NO_DSI_CONSISTENT_WITH_GR_OR_CONTINUOUS")
        self.assertEqual(len(res["harmonic_powers"]), 3)

    def test_injected_log_periodic_signal_detected_above_5sigma(self) -> None:
        fs = 4096.0
        n = 16384
        freqs = np.fft.rfftfreq(n, d=1.0 / fs)
        # Base 1/f^0.5 + modulación log-periódica en lambda = 210 en la banda [20, 2000] Hz
        amp = np.ones_like(freqs)
        band = freqs >= 20.0
        u = np.log(freqs[band] / 20.0) / np.log(DEFAULT_LAMBDA_DUST)
        amp[band] = (freqs[band] ** -0.5) * np.exp(0.8 * np.cos(2.0 * np.pi * u))
        rng = np.random.default_rng(7)
        phases = rng.uniform(0.0, 2.0 * np.pi, size=freqs.shape)
        phases[0] = 0.0
        phases[-1] = 0.0
        spectrum = amp * np.exp(1j * phases)
        strain = np.fft.irfft(spectrum, n=n)

        res = compute_log_periodic_spectrum(
            strain,
            sample_rate_hz=fs,
            f_min_hz=20.0,
            f_max_hz=2000.0,
            lambda_ratio=DEFAULT_LAMBDA_DUST,
        )
        self.assertGreaterEqual(res["dsi_z_score"], 5.0)
        self.assertTrue(res["detection_5sigma"])
        self.assertEqual(res["distinction_verdict"], "CANDIDATE_DSI_REQUIRES_O1_O4_CROSS_VALIDATION")

    def test_invalid_parameters_raise_value_error(self) -> None:
        arr = np.zeros(128, dtype=np.float64)
        with self.assertRaises(ValueError):
            compute_log_periodic_spectrum(arr, sample_rate_hz=4096.0, lambda_ratio=1.0)
        with self.assertRaises(ValueError):
            compute_log_periodic_spectrum(arr, sample_rate_hz=4096.0, f_min_hz=500.0, f_max_hz=100.0)

    def test_load_strain_from_npz_and_csv(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            t = np.arange(0, 128) / 4096.0
            y = np.sin(2.0 * np.pi * 100.0 * t)
            npz_path = tmp / "sample.npz"
            np.savez(npz_path, strain=y, sample_rate_hz=4096.0)
            loaded_y, fs = load_strain_from_file(npz_path)
            self.assertEqual(fs, 4096.0)
            self.assertTrue(np.allclose(loaded_y, y))

            csv_path = tmp / "sample.csv"
            np.savetxt(csv_path, np.column_stack([t, y]), delimiter=",")
            loaded_csv, fs_csv = load_strain_from_file(csv_path)
            self.assertAlmostEqual(fs_csv, 4096.0, places=3)
            self.assertTrue(np.allclose(loaded_csv, y))

    def test_fastapi_ligo_dsi_endpoint_and_metrics(self) -> None:
        client = TestClient(create_app())
        rng = np.random.default_rng(123)
        strain = rng.normal(0.0, 1.0, size=2048).tolist()
        resp = client.post(
            "/v1/ligo/analyze-dsi",
            json={
                "strain": strain,
                "sample_rate_hz": 4096.0,
                "f_min_hz": 20.0,
                "f_max_hz": 2000.0,
                "lambda_ratio": 210.0,
                "event_name": "GW150914_synthetic_check",
            },
        )
        self.assertEqual(resp.status_code, 200)
        body = resp.json()
        self.assertEqual(body["event_name"], "GW150914_synthetic_check")
        self.assertEqual(body["evidence_level"], "HIPOTESIS_TEST_OBSERVACIONAL")
        self.assertIn("dsi_z_score", body)

        bad_resp = client.post(
            "/v1/ligo/analyze-dsi",
            json={
                "strain": strain,
                "sample_rate_hz": 4096.0,
                "f_min_hz": 500.0,
                "f_max_hz": 100.0,
            },
        )
        self.assertEqual(bad_resp.status_code, 400)

        metrics_resp = client.get("/metrics")
        self.assertEqual(metrics_resp.status_code, 200)
        self.assertIn('agent_swarm_runs_total{workflow="ligo_dsi_analysis"} 2', metrics_resp.text)

    def test_cli_benchmark_execution(self) -> None:
        root = Path(__file__).resolve().parents[1]
        proc = subprocess.run(
            [sys.executable, str(root / "scripts" / "analyze_ligo_cli.py"), "--benchmark"],
            capture_output=True,
            text=True,
            check=True,
        )
        data = json.loads(proc.stdout)
        self.assertFalse(data["benchmark_white_noise"]["detection_5sigma"])
        self.assertTrue(data["benchmark_injected_dsi"]["detection_5sigma"])


if __name__ == "__main__":
    unittest.main()
