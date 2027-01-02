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


if __name__ == "__main__":
    unittest.main()
