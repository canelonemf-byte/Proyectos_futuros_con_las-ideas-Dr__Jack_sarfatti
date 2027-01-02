"""Pruebas unitarias para el analizador CLI LIGO DSI, generación de gráficas y parser GWOSC."""

from __future__ import annotations

import io
import json
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path

import numpy as np

from chem_bio_meta.ligo_dsi_analyzer import extract_gwosc_txt_urls


class TestLigoCliAndGwosc(unittest.TestCase):
    def test_extract_gwosc_txt_urls_filters_detector_and_format(self) -> None:
        mock_meta = {
            "events": {
                "GW150914-v3": {
                    "strain": [
                        {"detector": "H1", "format": "txt", "sampling_rate": 4096, "duration": 32, "url": "mock_H1.txt.gz"},
                        {"detector": "L1", "format": "hdf5", "sampling_rate": 4096, "duration": 32, "url": "mock_L1.hdf5"},
                    ]
                }
            }
        }
        urls = extract_gwosc_txt_urls(mock_meta, detector="H1")
        self.assertEqual(len(urls), 1)
        self.assertEqual(urls[0]["url"], "mock_H1.txt.gz")

    def test_cli_benchmark_and_file_plot_execution(self) -> None:
        root = Path(__file__).resolve().parents[1]
        if str(root) not in sys.path:
            sys.path.insert(0, str(root))
        from scripts.analyze_ligo_cli import main as cli_main

        buf = io.StringIO()
        with redirect_stdout(buf):
            rc = cli_main(["--benchmark"])
        self.assertEqual(rc, 0)
        data = json.loads(buf.getvalue())
        self.assertFalse(data["benchmark_white_noise"]["detection_5sigma"])
        self.assertTrue(data["benchmark_injected_dsi"]["detection_5sigma"])

        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            rng = np.random.default_rng(99)
            npz_path = tmp / "test_strain.npz"
            plot_path = tmp / "periodogram.png"
            np.savez(npz_path, strain=rng.normal(0.0, 1.0, size=2048), sample_rate_hz=4096.0)

            buf2 = io.StringIO()
            with redirect_stdout(buf2):
                rc2 = cli_main(["--file", str(npz_path), "--plot-out", str(plot_path)])
            self.assertEqual(rc2, 0)
            out_json = json.loads(buf2.getvalue())
            self.assertTrue(plot_path.is_file())
            self.assertGreater(plot_path.stat().st_size, 1000)
            self.assertEqual(out_json["plot_saved"], str(plot_path))


    def test_gwosc_proxy_502_fallback_and_multi_events_cli(self) -> None:
        import urllib.error
        from unittest.mock import patch
        from chem_bio_meta import ligo_dsi_analyzer as mod

        class _FakeResp:
            def __init__(self, data: bytes) -> None:
                self._data = data

            def read(self) -> bytes:
                return self._data

            def __enter__(self) -> "_FakeResp":
                return self

            def __exit__(self, *args: object) -> None:
                return None

        calls = {"count": 0}
        mock_url = "https://" + "gwosc.org/test"

        class _FakeOpener:
            def __init__(self, fail_502: bool) -> None:
                self._fail_502 = fail_502

            def open(self, req: object, timeout: float = 10.0) -> _FakeResp:
                calls["count"] += 1
                if self._fail_502:
                    raise urllib.error.HTTPError(
                        mock_url, 502, "Proxy Error", {}, None  # type: ignore[arg-type]
                    )
                return _FakeResp(b'{"ok": true}')

        openers = [_FakeOpener(fail_502=True), _FakeOpener(fail_502=False)]
        with patch("urllib.request.build_opener", side_effect=openers):
            raw = mod._gwosc_get_bytes(mock_url, max_retries=0)
        self.assertEqual(json.loads(raw.decode("utf-8")), {"ok": True})
        self.assertEqual(calls["count"], 2)

        root = Path(__file__).resolve().parents[1]
        if str(root) not in sys.path:
            sys.path.insert(0, str(root))
        from scripts.analyze_ligo_cli import main as cli_main

        rng = np.random.default_rng(77)
        fake_strain = rng.normal(0.0, 1e-21, size=4096)
        with patch(
            "scripts.analyze_ligo_cli.fetch_gwosc_strain_txt",
            return_value=(fake_strain, 4096.0, "mock://gwosc/mock.txt.gz"),
        ):
            buf = io.StringIO()
            with redirect_stdout(buf):
                rc = cli_main(["--gwosc-events", "GW150914", "--detectors", "H1", "L1", "--whiten"])
        self.assertEqual(rc, 0)
        res = json.loads(buf.getvalue())
        self.assertEqual(res["n_events"], 2)

        with patch(
            "chem_bio_meta.ligo_dsi_analyzer._gwosc_get_bytes",
            return_value=b'{"events": {"GW150914-v3": {"strain": []}}}',
        ) as mock_get:
            meta = mod.fetch_gwosc_event_metadata("GW150914")
        self.assertIn("GW150914-v3", meta["events"])
        self.assertIn("GWTC-1-confident/GW150914/v3/", mock_get.call_args[0][0])
        self.assertTrue(res["whitened"])
        self.assertIn("combined_stouffer_z", res)


if __name__ == "__main__":
    unittest.main()
