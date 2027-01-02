"""Análisis de Invariancia de Escala Discreta (DSI) para datos públicos de LIGO (O1-O4).

Nivel de evidencia:
- [HECHO]: Transformada de Fourier en ventanas (FFT) y ajuste espectral en escala logarítmica.
- [MODELO]: Protocolo de detección log-periódica con razón característica lambda = 210.
- [HIPOTESIS]: Presencia de modulación log-periódica en ondas gravitacionales (DUST vs. RG/Sarfatti).
"""

from __future__ import annotations

import gzip
import io
import json
import urllib.request
from pathlib import Path
from typing import Any

import numpy as np


DEFAULT_LAMBDA_DUST: float = 210.0  # [HIPOTESIS] Razón característica predicha por DUST
SIGMA_THRESHOLD: float = 5.0      # [HECHO] Criterio estadístico estándar > 5 sigma


def compute_log_periodic_spectrum(
    strain: np.ndarray,
    sample_rate_hz: float,
    f_min_hz: float = 20.0,
    f_max_hz: float = 2000.0,
    lambda_ratio: float = DEFAULT_LAMBDA_DUST,
    f0_hz: float = 20.0,
    n_harmonics: int = 3,
    n_scan: int = 120,
    include_scan_profile: bool = False,
) -> dict[str, Any]:
    """Analiza residuos espectrales log-log buscando modulación log-periódica [MODELO/HIPOTESIS].

    Protocolo:
    1. Calcula el espectro de potencia |rfft(strain * hann)|^2 en [f_min_hz, f_max_hz].
    2. Remuestrea el espectro en una malla uniforme en ln(f) para evitar sesgo hacia altas frecuencias.
    3. Remueve la tendencia de ley de potencias en (ln f, ln P) mediante ajuste lineal.
    4. Proyecta el residuo normalizado sobre la base log-periódica exp(-2*pi*i*k*ln(f/f0)/ln(lambda)).
    5. Evalúa el z-score empírico frente al fondo del periodograma en frecuencia logarítmica.
    """
    sig = np.asarray(strain, dtype=np.float64)
    if sig.ndim != 1 or sig.size < 64:
        raise ValueError("La serie 'strain' debe ser 1D con al menos 64 muestras.")
    if sample_rate_hz <= 0.0:
        raise ValueError("sample_rate_hz debe ser > 0.")
    if f_min_hz <= 0.0 or f_max_hz <= f_min_hz:
        raise ValueError("Se requiere 0 < f_min_hz < f_max_hz.")
    if lambda_ratio <= 1.0 or f0_hz <= 0.0:
        raise ValueError("Se requiere lambda_ratio > 1.0 y f0_hz > 0.")
    if n_harmonics < 1:
        raise ValueError("n_harmonics debe ser >= 1.")

    detrended = sig - np.mean(sig)
    window = np.hanning(sig.size)
    spectrum = np.fft.rfft(detrended * window)
    freqs = np.fft.rfftfreq(sig.size, d=1.0 / sample_rate_hz)

    nyquist = 0.5 * sample_rate_hz
    eff_max = min(f_max_hz, nyquist)
    mask = (freqs >= f_min_hz) & (freqs <= eff_max)
    freqs_band = freqs[mask]
    power_band = np.abs(spectrum[mask]) ** 2

    if freqs_band.size < 16:
        raise ValueError("Muy pocos bins de frecuencia en la banda seleccionada.")

    # Estabilización numérica y remuestreo uniforme en ln(f)
    eps = 1e-30 * max(float(np.max(power_band)), 1.0)
    log_f_raw = np.log(freqs_band)
    log_p_raw = np.log(power_band + eps)

    n_log_bins = max(128, min(1024, freqs_band.size))
    log_f = np.linspace(log_f_raw[0], log_f_raw[-1], n_log_bins)
    log_p = np.interp(log_f, log_f_raw, log_p_raw)

    # Remoción de continuo de ley de potencias en (ln f, ln P)
    poly_coeffs = np.polyfit(log_f, log_p, deg=1)
    continuum = np.polyval(poly_coeffs, log_f)
    residual = log_p - continuum
    res_std = float(np.std(residual))
    residual_norm = residual / res_std if res_std > 0.0 else residual

    # Coordenada log-periódica adimensional u = ln(f / f0) / ln(lambda_ratio)
    u_target = (log_f - np.log(f0_hz)) / np.log(lambda_ratio)
    harmonic_powers: list[float] = []
    for k in range(1, n_harmonics + 1):
        basis = np.exp(-2j * np.pi * k * u_target)
        coeff = np.mean(residual_norm * basis)
        harmonic_powers.append(float(np.abs(coeff) ** 2))

    target_power = float(harmonic_powers[0])

    # Barrido en frecuencia logarítmica omega_log (ciclos por ln(lambda)) para fondo estadístico
    scan_omegas = np.linspace(1.5, 12.0, n_scan)
    scan_powers = np.empty(n_scan, dtype=np.float64)
    for idx, omega_log in enumerate(scan_omegas):
        basis_scan = np.exp(-2j * np.pi * omega_log * u_target)
        scan_powers[idx] = float(np.abs(np.mean(residual_norm * basis_scan)) ** 2)

    bg_mean = float(np.mean(scan_powers))
    bg_std = float(np.std(scan_powers))
    if bg_std > 1e-12:
        z_score = float((target_power - bg_mean) / bg_std)
    else:
        z_score = 0.0

    detection_5sigma = bool(z_score >= SIGMA_THRESHOLD)
    verdict = (
        "CANDIDATE_DSI_REQUIRES_O1_O4_CROSS_VALIDATION"
        if detection_5sigma
        else "NO_DSI_CONSISTENT_WITH_GR_OR_CONTINUOUS"
    )

    result: dict[str, Any] = {
        "lambda_ratio": float(lambda_ratio),
        "n_samples": int(sig.size),
        "n_freq_bins": int(freqs_band.size),
        "sample_rate_hz": float(sample_rate_hz),
        "f_min_hz": float(f_min_hz),
        "f_max_hz": float(eff_max),
        "fundamental_power": target_power,
        "harmonic_powers": harmonic_powers,
        "background_mean_power": bg_mean,
        "background_std_power": bg_std,
        "dsi_z_score": z_score,
        "sigma_threshold": SIGMA_THRESHOLD,
        "detection_5sigma": detection_5sigma,
        "distinction_verdict": verdict,
        "evidence_level": "HIPOTESIS_TEST_OBSERVACIONAL",
    }
    if include_scan_profile:
        result["scan_omegas"] = [float(x) for x in scan_omegas]
        result["scan_powers"] = [float(x) for x in scan_powers]
    return result


def fetch_gwosc_event_metadata(event_name: str = "GW150914", timeout_s: float = 15.0) -> dict[str, Any]:
    """Consulta metadatos públicos de un evento en GWOSC (requiere red en el equipo local)."""
    url = f"https://gwosc.org/eventapi/json/GWTC-1-confident/{event_name}/v3/"
    req = urllib.request.Request(url, headers={"User-Agent": "proyecto-cuantico-multiescala/0.4"})
    with urllib.request.urlopen(req, timeout=timeout_s) as resp:
        return json.loads(resp.read().decode("utf-8"))


def extract_gwosc_txt_urls(metadata: dict[str, Any], detector: str = "H1") -> list[dict[str, Any]]:
    """Extrae URLs de series temporales en texto plano (.txt / .txt.gz) desde metadatos GWOSC."""
    events = metadata.get("events", {})
    matches: list[dict[str, Any]] = []
    for event_key, event_data in events.items():
        for item in event_data.get("strain", []):
            det = str(item.get("detector", ""))
            fmt = str(item.get("format", "")).lower()
            url = str(item.get("url", ""))
            if det.upper() == detector.upper() and ("txt" in fmt or url.endswith((".txt", ".txt.gz"))):
                matches.append(
                    {
                        "event_key": event_key,
                        "detector": det,
                        "sampling_rate": float(item.get("sampling_rate", 4096.0)),
                        "duration": float(item.get("duration", 32.0)),
                        "url": url,
                    }
                )
    return matches


def fetch_gwosc_strain_txt(
    event_name: str = "GW150914",
    detector: str = "H1",
    timeout_s: float = 30.0,
) -> tuple[np.ndarray, float, str]:
    """Descarga una serie temporal pública (.txt o .txt.gz) desde GWOSC en el equipo local."""
    metadata = fetch_gwosc_event_metadata(event_name=event_name, timeout_s=timeout_s)
    candidates = extract_gwosc_txt_urls(metadata, detector=detector)
    if not candidates:
        raise ValueError(
            f"No se encontraron archivos .txt/.txt.gz para {event_name} ({detector}) en GWOSC."
        )
    # Priorizar archivos más ligeros (duración mínima, ej. 32 s a 4096 Hz)
    candidates.sort(key=lambda c: (c["duration"], c["sampling_rate"]))
    chosen = candidates[0]
    req = urllib.request.Request(chosen["url"], headers={"User-Agent": "proyecto-cuantico-multiescala/0.4"})
    with urllib.request.urlopen(req, timeout=timeout_s) as resp:
        raw_bytes = resp.read()

    if chosen["url"].endswith(".gz"):
        text_data = gzip.decompress(raw_bytes).decode("utf-8")
    else:
        text_data = raw_bytes.decode("utf-8")

    strain = np.loadtxt(io.StringIO(text_data), dtype=np.float64)
    return np.ravel(strain), float(chosen["sampling_rate"]), str(chosen["url"])


def load_strain_from_file(
    path: str | Path,
    default_sample_rate_hz: float = 4096.0,
) -> tuple[np.ndarray, float]:
    """Carga una serie temporal de deformación (strain) desde .npz, .npy, .txt.gz o .csv/.txt."""
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(f"No se encontró el archivo de strain: {p}")

    name_lower = p.name.lower()
    if name_lower.endswith(".txt.gz") or name_lower.endswith(".csv.gz"):
        with gzip.open(p, "rt", encoding="utf-8") as f:
            delim = "," if ".csv" in name_lower else None
            arr = np.loadtxt(f, delimiter=delim, dtype=np.float64)
        if arr.ndim == 2 and arr.shape[1] >= 2:
            dt = float(np.median(np.diff(arr[:, 0])))
            if dt <= 0.0:
                raise ValueError("La columna de tiempo debe ser estrictamente creciente.")
            return arr[:, 1], 1.0 / dt
        return np.ravel(arr), float(default_sample_rate_hz)

    suffix = p.suffix.lower()
    if suffix == ".npz":
        data = np.load(p)
        strain = np.asarray(data["strain"], dtype=np.float64)
        fs = float(data["sample_rate_hz"]) if "sample_rate_hz" in data else float(default_sample_rate_hz)
        return strain, fs
    if suffix == ".npy":
        strain = np.asarray(np.load(p), dtype=np.float64)
        return strain, float(default_sample_rate_hz)
    if suffix in {".csv", ".txt"}:
        arr = np.loadtxt(p, delimiter="," if suffix == ".csv" else None, dtype=np.float64)
        if arr.ndim == 2 and arr.shape[1] >= 2:
            dt = float(np.median(np.diff(arr[:, 0])))
            if dt <= 0.0:
                raise ValueError("La columna de tiempo debe ser estrictamente creciente.")
            return arr[:, 1], 1.0 / dt
        return np.ravel(arr), float(default_sample_rate_hz)

    raise ValueError(f"Formato no soportado para strain sin h5py: {suffix}")
