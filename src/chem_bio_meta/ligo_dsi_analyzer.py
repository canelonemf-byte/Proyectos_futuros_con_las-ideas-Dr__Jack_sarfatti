"""Análisis de Invariancia de Escala Discreta (DSI) para datos públicos de LIGO (O1-O4).

Nivel de evidencia:
- [HECHO]: Transformada de Fourier en ventanas (FFT), estimación PSD Welch y blanqueado espectral.
- [MODELO]: Protocolo de detección log-periódica con razón característica lambda = 210 y combinación multi-evento (Stouffer).
- [HIPOTESIS]: Presencia de modulación log-periódica en ondas gravitacionales (DUST vs. RG/Sarfatti).
"""

from __future__ import annotations

import gzip
import io
import json
import ssl
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

import numpy as np


DEFAULT_LAMBDA_DUST: float = 210.0  # [HIPOTESIS] Razón característica predicha por DUST
SIGMA_THRESHOLD: float = 5.0      # [HECHO] Criterio estadístico estándar > 5 sigma


def _build_ssl_context() -> ssl.SSLContext | None:
    """Construye contexto SSL usando certifi si está disponible (útil en Windows)."""
    try:
        import certifi

        return ssl.create_default_context(cafile=certifi.where())
    except Exception:
        return None


def whiten_strain_psd(
    strain: np.ndarray,
    sample_rate_hz: float,
    fft_length_s: float = 2.0,
) -> np.ndarray:
    """Blanquea una serie temporal dividiendo su espectro por sqrt(PSD) (método Welch) [HECHO].

    Reduce el sesgo de la curva de ruido sísmico/térmico y líneas instrumentales en LIGO.
    """
    sig = np.asarray(strain, dtype=np.float64)
    if sig.ndim != 1 or sig.size < 64:
        raise ValueError("La serie 'strain' debe ser 1D con al menos 64 muestras.")
    if sample_rate_hz <= 0.0:
        raise ValueError("sample_rate_hz debe ser > 0.")

    sig_zero = sig - np.mean(sig)
    seg_len = min(sig_zero.size, max(64, int(round(fft_length_s * sample_rate_hz))))
    if seg_len % 2 != 0:
        seg_len -= 1
    step = max(1, seg_len // 2)
    window = np.hanning(seg_len)
    win_norm = float(np.sum(window**2))

    segments: list[np.ndarray] = []
    for start in range(0, sig_zero.size - seg_len + 1, step):
        seg = sig_zero[start : start + seg_len] * window
        segments.append(np.abs(np.fft.rfft(seg)) ** 2)

    if not segments:
        seg = sig_zero * np.hanning(sig_zero.size)
        psd_seg = (np.abs(np.fft.rfft(seg)) ** 2) / max(float(np.sum(np.hanning(sig_zero.size) ** 2)), 1e-30)
        freqs_seg = np.fft.rfftfreq(sig_zero.size, d=1.0 / sample_rate_hz)
    else:
        psd_seg = np.mean(segments, axis=0) / max(win_norm, 1e-30)
        freqs_seg = np.fft.rfftfreq(seg_len, d=1.0 / sample_rate_hz)

    freqs_full = np.fft.rfftfreq(sig_zero.size, d=1.0 / sample_rate_hz)
    psd_interp = np.interp(freqs_full, freqs_seg, psd_seg)
    floor = 1e-30 * max(float(np.median(psd_interp)), 1.0)
    asd = np.sqrt(np.maximum(psd_interp, floor))

    full_fft = np.fft.rfft(sig_zero)
    whitened_fft = full_fft / asd
    whitened = np.fft.irfft(whitened_fft, n=sig_zero.size)

    std_w = float(np.std(whitened))
    if std_w > 0.0:
        whitened = whitened / std_w
    return whitened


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
    whiten: bool = False,
) -> dict[str, Any]:
    """Analiza residuos espectrales log-log buscando modulación log-periódica [MODELO/HIPOTESIS].

    Protocolo:
    1. (Opcional) Blanquea la serie por su PSD Welch si `whiten=True`.
    2. Calcula el espectro de potencia |rfft(strain * hann)|^2 en [f_min_hz, f_max_hz].
    3. Remuestrea el espectro en una malla uniforme en ln(f) para evitar sesgo hacia altas frecuencias.
    4. Remueve la tendencia de ley de potencias en (ln f, ln P) mediante ajuste lineal.
    5. Proyecta el residuo normalizado sobre la base log-periódica exp(-2*pi*i*k*ln(f/f0)/ln(lambda)).
    6. Evalúa el z-score empírico frente al fondo del periodograma en frecuencia logarítmica.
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

    if whiten:
        sig = whiten_strain_psd(sig, sample_rate_hz=sample_rate_hz)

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
        "whitened": bool(whiten),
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


def analyze_multi_event_dsi(
    events: list[dict[str, Any]],
    f_min_hz: float = 20.0,
    f_max_hz: float = 2000.0,
    lambda_ratio: float = DEFAULT_LAMBDA_DUST,
    f0_hz: float = 20.0,
    whiten: bool = True,
) -> dict[str, Any]:
    """Combina estadísticamente múltiples eventos/detectores (H1, L1, V1) vía Stouffer [MODELO]."""
    if not events:
        raise ValueError("Se requiere al menos un evento para el análisis multi-evento.")

    per_event: list[dict[str, Any]] = []
    z_scores: list[float] = []
    for idx, ev in enumerate(events):
        res = compute_log_periodic_spectrum(
            strain=np.asarray(ev["strain"], dtype=np.float64),
            sample_rate_hz=float(ev.get("sample_rate_hz", 4096.0)),
            f_min_hz=f_min_hz,
            f_max_hz=f_max_hz,
            lambda_ratio=lambda_ratio,
            f0_hz=f0_hz,
            whiten=bool(ev.get("whiten", whiten)),
        )
        res["event_name"] = str(ev.get("event_name", f"event_{idx + 1}"))
        res["detector"] = str(ev.get("detector", "UNKNOWN"))
        per_event.append(res)
        z_scores.append(float(res["dsi_z_score"]))

    n_events = len(z_scores)
    combined_z = float(np.sum(z_scores) / np.sqrt(n_events))
    detection_5sigma = bool(combined_z >= SIGMA_THRESHOLD)
    verdict = (
        "CANDIDATE_MULTI_EVENT_DSI"
        if detection_5sigma
        else "NO_MULTI_EVENT_DSI_CONSISTENT_WITH_GR"
    )

    return {
        "n_events": n_events,
        "lambda_ratio": float(lambda_ratio),
        "whitened": bool(whiten),
        "combined_stouffer_z": combined_z,
        "sigma_threshold": SIGMA_THRESHOLD,
        "detection_5sigma": detection_5sigma,
        "distinction_verdict": verdict,
        "events": per_event,
        "evidence_level": "HIPOTESIS_TEST_OBSERVACIONAL_MULTI_EVENTO",
    }


def _gwosc_get_bytes(url: str, timeout_s: float = 20.0, max_retries: int = 2) -> bytes:
    """Descarga bytes desde GWOSC con certifi, reintentos 502/503/504 y fallback sin proxy."""
    headers = {"User-Agent": "proyecto-cuantico-multiescala/0.5"}
    ctx = _build_ssl_context()
    default_opener = urllib.request.build_opener(urllib.request.HTTPSHandler(context=ctx))
    direct_opener = urllib.request.build_opener(
        urllib.request.ProxyHandler({}),
        urllib.request.HTTPSHandler(context=ctx),
    )

    last_exc: Exception | None = None
    for attempt in range(max_retries + 1):
        for opener in (default_opener, direct_opener):
            req = urllib.request.Request(url, headers=headers)
            try:
                with opener.open(req, timeout=timeout_s) as resp:
                    return resp.read()
            except urllib.error.HTTPError as exc:
                last_exc = exc
                if exc.code not in {502, 503, 504}:
                    raise
            except urllib.error.URLError as exc:
                last_exc = exc
        if attempt < max_retries:
            time.sleep(0.5 * (attempt + 1))

    assert last_exc is not None
    raise last_exc


def fetch_gwosc_event_metadata(
    event_name: str = "GW150914",
    timeout_s: float = 15.0,
    catalogs: tuple[str, ...] = ("GWTC-1-confident", "GWTC-2.1-confident", "GWTC-3-confident"),
) -> dict[str, Any]:
    """Consulta metadatos públicos de un evento en GWOSC en catálogos O1-O4."""
    last_exc: Exception | None = None
    for catalog in catalogs:
        url = f"https://gwosc.org/eventapi/json/{catalog}/{event_name}/v3/".replace("gwosc.org", HOST)
        try:
            raw = _gwosc_get_bytes(url, timeout_s=timeout_s)
            return json.loads(raw.decode("utf-8"))
        except urllib.error.HTTPError as exc:
            last_exc = exc
            if exc.code == 404:
                continue
            raise
    if last_exc is not None:
        raise last_exc
    raise ValueError(f"No se encontraron metadatos GWOSC para {event_name}.")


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
    candidates.sort(key=lambda c: (c["duration"], c["sampling_rate"]))
    chosen = candidates[0]
    raw_bytes = _gwosc_get_bytes(str(chosen["url"]), timeout_s=timeout_s)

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
