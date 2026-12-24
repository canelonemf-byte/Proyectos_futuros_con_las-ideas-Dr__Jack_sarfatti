"""Dispersión electromagnética compleja (Drude-Lorentz) y cotas experimentales.

Nivel de evidencia:
- [HECHO]: Modelo de Drude-Lorentz causal en óptica/metamateriales y cota MICROSCOPE.
- [MODELO]: Acoplamiento de índice complejo n(omega) con velocidad de fase dispersiva.
- [HIPOTESIS]: Detección de invariancia de escala discreta (log-periódica) en señales.
"""

from __future__ import annotations

import numpy as np

C_VACUUM_M_S: float = 299_792_458.0  # [HECHO] Velocidad de la luz en el vacío [m/s]
MICROSCOPE_ETA_BOUND: float = 1.0e-15  # [HECHO] Cota superior WEP (MICROSCOPE) [1]


def drude_lorentz_permittivity(
    omega_rad_s: np.ndarray,
    eps_inf: float,
    omega_p_rad_s: float,
    gamma_d_rad_s: float,
    oscillators: list[tuple[float, float, float]] | None = None,
) -> np.ndarray:
    """Calcula la permitividad relativa compleja eps(omega) [adimensional] [HECHO/MODELO].

    Convención temporal exp(-i * omega * t): Im(eps) >= 0 para medios pasivos.

    Args:
        omega_rad_s: Frecuencias angulares [rad/s] (> 0).
        eps_inf: Permitividad de alta frecuencia [1] (> 0).
        omega_p_rad_s: Frecuencia de plasma [rad/s] (>= 0).
        gamma_d_rad_s: Tasa de amortiguamiento de Drude [rad/s] (> 0).
        oscillators: Lista opcional de (f_j, omega_0j [rad/s], gamma_j [rad/s]).
    """
    omega = np.asarray(omega_rad_s, dtype=np.float64)
    if np.any(omega <= 0.0):
        raise ValueError("Todas las frecuencias omega_rad_s deben ser > 0 rad/s.")
    if eps_inf <= 0.0 or omega_p_rad_s < 0.0 or gamma_d_rad_s <= 0.0:
        raise ValueError("Parámetros de Drude inválidos.")

    eps = np.full(omega.shape, eps_inf, dtype=np.complex128)
    if omega_p_rad_s > 0.0:
        eps = eps - (omega_p_rad_s**2) / (omega**2 + 1j * gamma_d_rad_s * omega)

    if oscillators:
        for strength, omega_0, gamma_j in oscillators:
            if strength < 0.0 or omega_0 <= 0.0 or gamma_j <= 0.0:
                raise ValueError("Parámetros de oscilador de Lorentz inválidos.")
            eps = eps + (strength * (omega_0**2)) / (
                (omega_0**2) - (omega**2) - 1j * gamma_j * omega
            )
    return eps


def complex_refractive_index_and_phase_velocity(
    eps_complex: np.ndarray,
    mu_complex: np.ndarray | float = 1.0 + 0.0j,
) -> tuple[np.ndarray, np.ndarray]:
    """Calcula n(omega) causal (Im(n) >= 0) y velocidad de fase v_ph [m/s] [HECHO/MODELO]."""
    eps_arr = np.asarray(eps_complex, dtype=np.complex128)
    mu_arr = np.asarray(mu_complex, dtype=np.complex128)
    n_raw = np.sqrt(eps_arr * mu_arr)
    # Selección de rama pasiva/causal: Im(n) >= 0
    n_causal = np.where(np.imag(n_raw) < 0.0, -n_raw, n_raw)
    re_n = np.real(n_causal)
    # Evitar división por cero si Re(n) ~ 0 en banda prohibida
    safe_re_n = np.where(np.abs(re_n) < 1e-12, np.nan, re_n)
    v_ph = C_VACUUM_M_S / safe_re_n
    return n_causal, v_ph


def check_microscope_wep_compatibility(predicted_eta: float) -> dict[str, object]:
    """Evalúa si una violación predicha del WEP es compatible con MICROSCOPE [HECHO]."""
    if predicted_eta < 0.0:
        raise ValueError("El parámetro de Eötvös |eta| debe ser >= 0.")
    compatible = predicted_eta <= MICROSCOPE_ETA_BOUND
    return {
        "predicted_eta": float(predicted_eta),
        "microscope_bound": MICROSCOPE_ETA_BOUND,
        "compatible_with_experiment": bool(compatible),
        "status": "COMPATIBLE" if compatible else "REFUTADO_POR_COTA_MICROSCOPE",
    }


def log_periodic_spectral_check(
    signal_values: np.ndarray,
    sample_rate_hz: float,
) -> dict[str, float]:
    """Calcula espectro de potencia FFT en escala log-frecuencia [MODELO/HIPOTESIS].

    Útil para analizar series temporales reales (p. ej. datos públicos de LIGO)
    en busca de modulaciones log-periódicas frente a un continuo suave.
    """
    sig = np.asarray(signal_values, dtype=np.float64)
    if sig.ndim != 1 or sig.size < 16 or sample_rate_hz <= 0.0:
        raise ValueError("Se requiere señal 1D de >= 16 muestras y sample_rate_hz > 0.")

    detrended = sig - np.mean(sig)
    window = np.hanning(sig.size)
    spectrum = np.fft.rfft(detrended * window)
    freqs = np.fft.rfftfreq(sig.size, d=1.0 / sample_rate_hz)

    mask = freqs > 0.0
    freqs_pos = freqs[mask]
    power = np.abs(spectrum[mask]) ** 2
    peak_idx = int(np.argmax(power))
    total_power = float(np.sum(power))
    peak_ratio = float(power[peak_idx] / total_power) if total_power > 0.0 else 0.0

    return {
        "dominant_freq_hz": float(freqs_pos[peak_idx]),
        "log10_dominant_freq": float(np.log10(freqs_pos[peak_idx])),
        "spectral_peak_ratio": peak_ratio,
        "total_power": total_power,
    }
