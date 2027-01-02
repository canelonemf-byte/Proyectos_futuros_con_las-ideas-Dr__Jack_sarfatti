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
    analyze_multi_event_dsi,
    compute_log_periodic_spectrum,
    load_strain_from_file,
    whiten_strain_psd,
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
    def test_whitening_and_multi_event_stouffer_endpoint(self) -> None:
        rng = np.random.default_rng(99)
        fs = 4096.0
        n = 8192
        # Ruido coloreado (1/f) + línea instrumental de 60 Hz
        t = np.arange(n) / fs
        raw = np.cumsum(rng.normal(0.0, 1e-3, size=n)) + 0.5 * np.sin(2.0 * np.pi * 60.0 * t)
        whitened = whiten_strain_psd(raw, sample_rate_hz=fs, fft_length_s=1.0)
        self.assertEqual(whitened.shape, raw.shape)
        self.assertAlmostEqual(float(np.std(whitened)), 1.0, delta=0.1)

        res_w = compute_log_periodic_spectrum(raw, sample_rate_hz=fs, whiten=True)
        self.assertTrue(res_w["whitened"])
        self.assertFalse(res_w["detection_5sigma"])

        multi = analyze_multi_event_dsi(
            events=[
                {"event_name": "GW150914", "detector": "H1", "strain": raw, "sample_rate_hz": fs},
                {"event_name": "GW150914", "detector": "L1", "strain": rng.normal(0.0, 1.0, size=n), "sample_rate_hz": fs},
            ],
            whiten=True,
        )
        self.assertEqual(multi["n_events"], 2)
        self.assertFalse(multi["detection_5sigma"])
        self.assertEqual(multi["distinction_verdict"], "NO_MULTI_EVENT_DSI_CONSISTENT_WITH_GR")

        client = TestClient(create_app())
        resp = client.post(
            "/v1/ligo/analyze-multi",
            json={
                "events": [
                    {"event_name": "GW_A", "detector": "H1", "strain": rng.normal(0.0, 1.0, size=2048).tolist()},
                    {"event_name": "GW_A", "detector": "L1", "strain": rng.normal(0.0, 1.0, size=2048).tolist()},
                ],
                "whiten": True,
            },
        )
        self.assertEqual(resp.status_code, 200)
        self.assertEqual(resp.json()["n_events"], 2)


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
