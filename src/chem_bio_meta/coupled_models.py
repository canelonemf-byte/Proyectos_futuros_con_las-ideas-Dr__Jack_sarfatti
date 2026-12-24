"""Ecuaciones de acoplamiento metamaterial, transporte/reacción y escalas log [MODELO].

Unidades SI estrictas en todas las firmas de función.
Parámetros sin respaldo experimental deben pasarse explícitamente como argumentos
simbólicos (marcados [NO_CONFIRMADO] en data/parametros_simbolicos.csv).
"""

from __future__ import annotations

import numpy as np


def purcell_factor(
    wavelength_m: float,
    q_factor: float,
    v_eff_m3: float,
    psi_fractal: float,
) -> float:
    """Calcula el factor de Purcell F_p [adimensional] [MODELO].

    F_p = (3 / (4 * pi^2)) * (lambda^3 * Q / V_eff) * Psi(D_f)
    """
    if wavelength_m <= 0.0 or q_factor <= 0.0 or v_eff_m3 <= 0.0 or psi_fractal <= 0.0:
        raise ValueError("Todos los parámetros físicos de Purcell deben ser > 0.")
    prefactor = 3.0 / (4.0 * np.pi**2)
    return float(prefactor * ((wavelength_m**3) * q_factor / v_eff_m3) * psi_fractal)


def log_kinetic_modulation(
    f_purcell: float,
    delta_ea_j: float,
    omega_c_rad_s: float,
    temperature_k: float,
    alpha_cav: float,
) -> float:
    """Calcula ln(k_eff / k_0) bajo modulación de cavidad [HIPÓTESIS].

    Args:
        f_purcell: Factor de Purcell [1].
        delta_ea_j: Energía de activación [J].
        omega_c_rad_s: Frecuencia angular de cavidad [rad/s].
        temperature_k: Temperatura local [K] ([NO_CONFIRMADO] en interfaz).
        alpha_cav: Constante de acoplamiento luz-reacción [1] ([NO_CONFIRMADO]).
    """
    if temperature_k <= 0.0 or f_purcell < 0.0:
        raise ValueError("temperature_k debe ser > 0 K y f_purcell >= 0.")
    hbar_j_s = 1.054571817e-34  # [HECHO] Constante de Planck reducida [J*s]
    k_b_j_k = 1.380649e-23      # [HECHO] Constante de Boltzmann [J/K]
    barrier_eff = delta_ea_j - alpha_cav * hbar_j_s * omega_c_rad_s * np.log(f_purcell + 1.0)
    return float(-barrier_eff / (k_b_j_k * temperature_k))


def frohlich_order_and_kl(
    mode_amplitudes: np.ndarray,
    eq_probs: np.ndarray,
) -> tuple[float, float]:
    """Calcula parámetro de orden de Fröhlich O_F y divergencia D_KL [MODELO]."""
    powers = np.abs(mode_amplitudes) ** 2
    total_power = float(np.sum(powers))
    if total_power <= 0.0:
        raise ValueError("La potencia modal total debe ser > 0.")
    probs = powers / total_power
    order_param = float(probs[0])
    # Evitar log(0) manteniendo soporte positivo en equilibrio
    mask = probs > 0.0
    if np.any(eq_probs[mask] <= 0.0):
        raise ValueError("Las probabilidades de equilibrio deben ser > 0.")
    d_kl = float(np.sum(probs[mask] * np.log(probs[mask] / eq_probs[mask])))
    return order_param, d_kl


def reaction_diffusion_step_1d(
    conc_mol_m3: np.ndarray,
    diffusivity_m2_s: float,
    reaction_rate_mol_m3_s: np.ndarray,
    dx_m: float,
    dt_s: float,
) -> np.ndarray:
    """Paso explícito 1D de reacción-difusión (volúmenes finitos, flujo nulo en bordes) [MODELO]."""
    if diffusivity_m2_s < 0.0 or dx_m <= 0.0 or dt_s <= 0.0:
        raise ValueError("Parámetros espaciales/temporales inválidos.")
    if diffusivity_m2_s * dt_s / (dx_m**2) > 0.5:
        raise ValueError("Paso dt_s viola estabilidad CFL (D*dt/dx^2 <= 0.5).")
    laplacian = np.zeros_like(conc_mol_m3, dtype=np.float64)
    laplacian[1:-1] = (conc_mol_m3[2:] - 2.0 * conc_mol_m3[1:-1] + conc_mol_m3[:-2]) / (dx_m**2)
    laplacian[0] = (conc_mol_m3[1] - conc_mol_m3[0]) / (dx_m**2)
    laplacian[-1] = (conc_mol_m3[-2] - conc_mol_m3[-1]) / (dx_m**2)
    updated = conc_mol_m3 + dt_s * (diffusivity_m2_s * laplacian + reaction_rate_mol_m3_s)
    return np.maximum(updated, 0.0)
