"""CLI para ejecutar el análisis de Invariancia de Escala Discreta (LIGO DSI).

Uso:
  PYTHONPATH=src python scripts/analyze_ligo_cli.py --benchmark
  PYTHONPATH=src python scripts/analyze_ligo_cli.py --file ruta/a/strain.npz --sample-rate 4096 --whiten
  PYTHONPATH=src python scripts/analyze_ligo_cli.py --multi-files h1.txt.gz l1.txt.gz --whiten
  PYTHONPATH=src python scripts/analyze_ligo_cli.py --gwosc-event GW150914 --detector H1 --whiten --plot-out gw150914_dsi.png
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from chem_bio_meta.ligo_dsi_analyzer import (  # noqa: E402
    analyze_multi_event_dsi,
    compute_log_periodic_spectrum,
    fetch_gwosc_strain_txt,
    load_strain_from_file,
)


def save_dsi_periodogram_plot(result: dict[str, Any], out_path: str | Path, title_label: str) -> Path:
    """Genera una gráfica PNG del periodograma log-periódico frente al umbral 5-sigma."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    omegas = result.get("scan_omegas", [])
    powers = result.get("scan_powers", [])
    if not omegas or not powers:
        raise ValueError("El resultado debe incluir scan_omegas y scan_powers para graficar.")

    fig, ax = plt.subplots(figsize=(9, 4.8))
    ax.plot(omegas, powers, color="#4d4d4d", linewidth=1.6, label="Fondo del periodograma (barrido ω_log)")
    ax.scatter(
        [1.0],
        [result["fundamental_power"]],
        color="#d55e00" if result["detection_5sigma"] else "#0072b2",
        s=90,
        zorder=5,
        label=f"Fundamental λ={result['lambda_ratio']:.0f} (z={result['dsi_z_score']:.2f}σ)",
    )
    bg_threshold = result["background_mean_power"] + result["sigma_threshold"] * result["background_std_power"]
    ax.axhline(bg_threshold, color="#d55e00", linestyle="--", linewidth=1.2, label="Umbral 5σ")
    ax.set_title(f"Periodograma Log-Periódico LIGO DSI — {title_label}")
    ax.set_xlabel("Frecuencia logarítmica ω_log (ciclos por ln λ)")
    ax.set_ylabel("Potencia espectral normalizada [1]")
    ax.grid(True, alpha=0.3)
    ax.legend(loc="best")
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return out


def run_benchmark(sample_rate_hz: float = 4096.0, lambda_ratio: float = 210.0) -> dict[str, object]:
    """Ejecuta un contraste controlado entre ruido blanco y señal log-periódica inyectada."""
    rng = np.random.default_rng(42)
    n_samples = 16384

    noise = rng.normal(0.0, 1e-21, size=n_samples)
    res_noise = compute_log_periodic_spectrum(
        noise,
        sample_rate_hz=sample_rate_hz,
        lambda_ratio=lambda_ratio,
    )

    freqs = np.fft.rfftfreq(n_samples, d=1.0 / sample_rate_hz)
    amp = np.ones_like(freqs)
    band = freqs >= 20.0
    u = np.log(freqs[band] / 20.0) / np.log(lambda_ratio)
    amp[band] = (freqs[band] ** -0.5) * np.exp(0.8 * np.cos(2.0 * np.pi * u))
    phases = rng.uniform(0.0, 2.0 * np.pi, size=freqs.shape)
    phases[0] = 0.0
    phases[-1] = 0.0
    injected = np.fft.irfft(amp * np.exp(1j * phases), n=n_samples)
    res_injected = compute_log_periodic_spectrum(
        injected,
        sample_rate_hz=sample_rate_hz,
        lambda_ratio=lambda_ratio,
    )

    return {
        "benchmark_white_noise": res_noise,
        "benchmark_injected_dsi": res_injected,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Analizador LIGO DSI (lambda=210) en línea de comandos.")
    parser.add_argument("--file", type=str, help="Archivo .npz, .npy, .txt.gz o .csv/.txt con serie strain.")
    parser.add_argument(
        "--multi-files",
        nargs="+",
        type=str,
        help="Múltiples archivos de strain para combinación estadística Stouffer.",
    )
    parser.add_argument("--gwosc-event", type=str, help="Evento público GWOSC (ej. GW150914) para descargar y analizar.")
    parser.add_argument(
        "--gwosc-events",
        nargs="+",
        type=str,
        help="Lista de eventos públicos GWOSC para análisis multi-evento Stouffer.",
    )
    parser.add_argument("--detector", type=str, default="H1", help="Detector LIGO/Virgo (H1, L1, V1).")
    parser.add_argument(
        "--detectors",
        nargs="+",
        type=str,
        default=["H1", "L1"],
        help="Detectores para --gwosc-events (por defecto H1 L1).",
    )
    parser.add_argument("--sample-rate", type=float, default=4096.0, help="Frecuencia de muestreo [Hz].")
    parser.add_argument("--lambda-ratio", type=float, default=210.0, help="Razón de escala discreta.")
    parser.add_argument("--f-min", type=float, default=20.0, help="Frecuencia mínima [Hz].")
    parser.add_argument("--f-max", type=float, default=2000.0, help="Frecuencia máxima [Hz].")
    parser.add_argument("--whiten", action="store_true", help="Aplica blanqueado espectral por PSD Welch antes de la FFT.")
    parser.add_argument("--plot-out", type=str, help="Ruta opcional PNG para guardar el periodograma log-periódico.")
    parser.add_argument("--benchmark", action="store_true", help="Ejecuta benchmark sintético de control.")
    args = parser.parse_args(argv)

    if args.benchmark:
        report = run_benchmark(sample_rate_hz=args.sample_rate, lambda_ratio=args.lambda_ratio)
        print(json.dumps(report, indent=2, ensure_ascii=False))
        return 0

    if args.multi_files:
        events: list[dict[str, Any]] = []
        for fpath in args.multi_files:
            strain, fs = load_strain_from_file(fpath, default_sample_rate_hz=args.sample_rate)
            events.append(
                {
                    "event_name": Path(fpath).name,
                    "detector": args.detector,
                    "strain": strain,
                    "sample_rate_hz": fs,
                }
            )
        multi_res = analyze_multi_event_dsi(
            events=events,
            f_min_hz=args.f_min,
            f_max_hz=args.f_max,
            lambda_ratio=args.lambda_ratio,
            whiten=args.whiten,
        )
        print(json.dumps(multi_res, indent=2, ensure_ascii=False))
        return 0

    if args.gwosc_events:
        gw_events: list[dict[str, Any]] = []
        for ev_name in args.gwosc_events:
            for det in args.detectors:
                strain, fs, src_url = fetch_gwosc_strain_txt(event_name=ev_name, detector=det)
                gw_events.append(
                    {
                        "event_name": ev_name,
                        "detector": det,
                        "gwosc_url": src_url,
                        "strain": strain,
                        "sample_rate_hz": fs,
                    }
                )
        multi_res = analyze_multi_event_dsi(
            events=gw_events,
            f_min_hz=args.f_min,
            f_max_hz=args.f_max,
            lambda_ratio=args.lambda_ratio,
            whiten=args.whiten,
        )
        print(json.dumps(multi_res, indent=2, ensure_ascii=False))
        return 0

    source_label = ""
    if args.gwosc_event:
        strain, fs, source_url = fetch_gwosc_strain_txt(
            event_name=args.gwosc_event,
            detector=args.detector,
        )
        source_label = f"{args.gwosc_event} ({args.detector})"
        extra_meta: dict[str, Any] = {"gwosc_url": source_url, "event": args.gwosc_event, "detector": args.detector}
    elif args.file:
        strain, fs = load_strain_from_file(args.file, default_sample_rate_hz=args.sample_rate)
        source_label = Path(args.file).name
        extra_meta = {"file": args.file}
    else:
        parser.error("Debes especificar --file <ruta>, --multi-files ..., --gwosc-event <evento> o --benchmark.")
        return 2

    result = compute_log_periodic_spectrum(
        strain=strain,
        sample_rate_hz=fs,
        f_min_hz=args.f_min,
        f_max_hz=args.f_max,
        lambda_ratio=args.lambda_ratio,
        include_scan_profile=bool(args.plot_out),
        whiten=args.whiten,
    )
    result.update(extra_meta)

    if args.plot_out:
        saved = save_dsi_periodogram_plot(result, args.plot_out, title_label=source_label)
        result["plot_saved"] = str(saved)
        result.pop("scan_omegas", None)
        result.pop("scan_powers", None)

    print(json.dumps(result, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
