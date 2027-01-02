"""Dispersión electromagnética compleja (Drude-Lorentz) y cotas experimentales.

Nivel de evidencia:
- [HECHO]: Modelo de Drude-Lorentz causal en óptica/metamateriales y cota MICROSCOPE.
- [MODELO]: Acoplamiento de índice complejo n(omega) con velocidad de fase dispersiva y barridos de banda.
- [HIPOTESIS]: Detección de invariancia de escala discreta (log-periódica) y corrección PVLAS epsilon_duccion ~ 1e-9.
"""

from __future__ import annotations

from typing import Any

import numpy as np

C_VACUUM_M_S: float = 299_792_458.0  # [HECHO] Velocidad de la luz en el vacío [m/s]
MICROSCOPE_ETA_BOUND: float = 1.0e-15  # [HECHO] Cota superior WEP (MICROSCOPE) [1]
DEFAULT_PVLAS_EPSILON_DUCCION: float = 1.0e-9  # [HIPOTESIS] Corrección DUST sobre birrefringencia QED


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


def drude_lorentz_metamaterial_sweep(
    freqs_hz: np.ndarray,
    eps_inf: float = 2.25,
    omega_p_rad_s: float = 1.0e15,
    gamma_d_rad_s: float = 1.0e13,
    oscillators: list[tuple[float, float, float]] | None = None,
    mu_complex: complex = 1.0 + 0.0j,
) -> dict[str, Any]:
    """Evalúa un barrido espectral completo de un metamaterial dispersivo [HECHO/MODELO].

    Devuelve permitividad compleja, índice causal n(omega), velocidad de fase v_ph,
    coeficiente de absorción lineal alpha(omega) [1/m] y verificación de pasividad.
    """
    freqs = np.asarray(freqs_hz, dtype=np.float64)
    if freqs.ndim != 1 or freqs.size < 2 or np.any(freqs <= 0.0):
        raise ValueError("freqs_hz debe ser un vector 1D con al menos 2 frecuencias > 0 Hz.")

    omega = 2.0 * np.pi * freqs
    eps = drude_lorentz_permittivity(
        omega_rad_s=omega,
        eps_inf=eps_inf,
        omega_p_rad_s=omega_p_rad_s,
        gamma_d_rad_s=gamma_d_rad_s,
        oscillators=oscillators,
    )
    n_causal, v_ph = complex_refractive_index_and_phase_velocity(eps, mu_complex=mu_complex)
    alpha_m_inv = 2.0 * omega * np.imag(n_causal) / C_VACUUM_M_S

    passive_eps = bool(np.all(np.imag(eps) >= -1e-12))
    passive_n = bool(np.all(np.imag(n_causal) >= -1e-12))
    has_enz_or_slow_light = bool(np.any(np.abs(np.real(eps)) < 0.1) or np.any(np.abs(v_ph) < 0.2 * C_VACUUM_M_S))

    return {
        "n_points": int(freqs.size),
        "freq_min_hz": float(np.min(freqs)),
        "freq_max_hz": float(np.max(freqs)),
        "passive_causal": bool(passive_eps and passive_n),
        "has_enz_or_slow_light": has_enz_or_slow_light,
        "min_re_eps": float(np.min(np.real(eps))),
        "max_im_eps": float(np.max(np.imag(eps))),
        "max_absorption_m_inv": float(np.max(alpha_m_inv)),
        "freqs_hz": [float(x) for x in freqs],
        "eps_real": [float(x) for x in np.real(eps)],
        "eps_imag": [float(x) for x in np.imag(eps)],
        "n_real": [float(x) for x in np.real(n_causal)],
        "n_imag": [float(x) for x in np.imag(n_causal)],
        "v_ph_m_s": [None if np.isnan(x) else float(x) for x in v_ph],
        "alpha_m_inv": [float(x) for x in alpha_m_inv],
        "evidence_level": "MODELO_DISPERSIVO_CAUSAL",
    }


def calibrate_enz_parameters(
    target_freq_hz: float,
    eps_inf: float = 2.25,
    loss_ratio: float = 0.01,
) -> dict[str, Any]:
    """Calibra analíticamente (omega_p, gamma_d) para ubicar el cruce ENZ en target_freq_hz [MODELO].

    Condición de cruce Epsilon-Near-Zero:
      Re(eps(omega)) = eps_inf - omega_p^2 / (omega^2 + gamma_d^2) = 0
      => omega_p = omega_target * sqrt(eps_inf * (1 + loss_ratio^2))
    """
    if target_freq_hz <= 0.0:
        raise ValueError("target_freq_hz debe ser > 0 Hz.")
    if eps_inf <= 0.0:
        raise ValueError("eps_inf debe ser > 0.")
    if loss_ratio <= 0.0 or loss_ratio >= 1.0:
        raise ValueError("loss_ratio (gamma_d / omega_target) debe estar en (0, 1).")

    omega_target = 2.0 * np.pi * float(target_freq_hz)
    gamma_d = float(loss_ratio) * omega_target
    omega_p = omega_target * float(np.sqrt(float(eps_inf) * (1.0 + float(loss_ratio) ** 2)))

    eps_at_target = drude_lorentz_permittivity(
        omega_rad_s=np.array([omega_target], dtype=np.float64),
        eps_inf=eps_inf,
        omega_p_rad_s=omega_p,
        gamma_d_rad_s=gamma_d,
    )
    n_causal, v_ph = complex_refractive_index_and_phase_velocity(eps_at_target)

    return {
        "target_freq_hz": float(target_freq_hz),
        "target_wavelength_um": float(C_VACUUM_M_S / float(target_freq_hz) * 1.0e6),
        "eps_inf": float(eps_inf),
        "loss_ratio": float(loss_ratio),
        "omega_p_rad_s": float(omega_p),
        "gamma_d_rad_s": float(gamma_d),
        "eps_real_at_target": float(np.real(eps_at_target[0])),
        "eps_imag_at_target": float(np.imag(eps_at_target[0])),
        "n_real_at_target": float(np.real(n_causal[0])),
        "v_ph_over_c_at_target": float(v_ph[0] / C_VACUUM_M_S),
        "passive_causal": bool(np.imag(eps_at_target[0]) >= 0.0 and np.imag(n_causal[0]) >= 0.0),
        "evidence_level": "MODELO_CALIBRACION_ENZ",
    }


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


def evaluate_pvlas_birefringence_test(
    delta_theta_qed_rad: float,
    epsilon_duccion: float = DEFAULT_PVLAS_EPSILON_DUCCION,
    measured_relative_uncertainty: float | None = None,
    magnetic_field_t: float = 5.0,
) -> dict[str, object]:
    """Evalúa la predicción de birrefringencia del vacío en PVLAS [MODELO/HIPOTESIS].

    Modelo de prueba:
      Delta_theta = Delta_theta_QED * (1 + epsilon_duccion), con B ~ 5 T.
    """
    if delta_theta_qed_rad <= 0.0:
        raise ValueError("delta_theta_qed_rad debe ser > 0 rad.")
    if magnetic_field_t <= 0.0:
        raise ValueError("magnetic_field_t debe ser > 0 T.")
    if measured_relative_uncertainty is not None and measured_relative_uncertainty <= 0.0:
        raise ValueError("measured_relative_uncertainty debe ser > 0 si se especifica.")

    enhancement_factor = 1.0 + float(epsilon_duccion)
    delta_theta_pred = float(delta_theta_qed_rad) * enhancement_factor
    delta_theta_excess = float(delta_theta_qed_rad) * float(epsilon_duccion)

    snr: float | None = None
    resolvable_5sigma: bool | None = None
    status = "PREDICCION_NO_TESTEADA_SIN_INCERTIDUMBRE"
    if measured_relative_uncertainty is not None:
        snr = float(abs(epsilon_duccion) / measured_relative_uncertainty)
        resolvable_5sigma = bool(snr >= 5.0)
        status = (
            "RESOLUBLE_A_5SIGMA"
            if resolvable_5sigma
            else "NO_RESOLUBLE_BAJO_SENSIBILIDAD_ACTUAL"
        )

    return {
        "magnetic_field_t": float(magnetic_field_t),
        "delta_theta_qed_rad": float(delta_theta_qed_rad),
        "epsilon_duccion": float(epsilon_duccion),
        "enhancement_factor": enhancement_factor,
        "delta_theta_predicted_rad": delta_theta_pred,
        "delta_theta_excess_rad": delta_theta_excess,
        "measured_relative_uncertainty": measured_relative_uncertainty,
        "signal_to_noise_ratio": snr,
        "resolvable_5sigma": resolvable_5sigma,
        "status": status,
        "evidence_level": "HIPOTESIS_TEST_PVLAS",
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
