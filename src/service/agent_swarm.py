"""Orquestación determinista del enjambre de agentes sobre los módulos científicos."""

from __future__ import annotations

import numpy as np

from algorithms.hybrid_optimizer import hybrid_optimize, multiscale_objective
from bots.repo_auditor import run_audit
from chem_bio_meta.coupled_models import (
    frohlich_order_and_kl,
    purcell_factor,
    reaction_diffusion_step_1d,
)
from chem_bio_meta.spectral_and_bounds import (
    check_microscope_wep_compatibility,
    complex_refractive_index_and_phase_velocity,
    drude_lorentz_permittivity,
)
from quantum_core.ansatz_hamiltonian import expectation_cost, fractal_node_density


def run_multiscale_swarm_pipeline(
    wavelength_m: float = 1.55e-6,
    q_factor: float = 1.0e4,
    v_eff_m3: float = 1.0e-18,
    psi_fractal: float = 1.61803398875,
    f_purcell_target: float | None = None,
    predicted_wep_eta: float = 0.0,
) -> dict[str, object]:
    """Ejecuta el flujo completo de los 5 agentes especializados en modo simulación."""
    # 1. ORQ-01 & BOT-GITHUB-05: auditoría de integridad
    audit_ok, audit_errors = run_audit()

    # 2. QMETA-02: dispersión compleja Drude-Lorentz + densidad fractal + costo H(theta)
    omega = np.array([2.0 * np.pi * 2.99792458e8 / wavelength_m], dtype=np.float64)
    eps = drude_lorentz_permittivity(
        omega_rad_s=omega,
        eps_inf=2.25,
        omega_p_rad_s=1.0e15,
        gamma_d_rad_s=1.0e13,
    )
    n_complex, v_ph = complex_refractive_index_and_phase_velocity(eps)
    rho_nodes = fractal_node_density(s_0=1.0, k_iter=3)
    h_expectation = expectation_cost(np.array([0.8, 0.2, 0.1]))

    # 3. CHEMBIO-03: factor de Purcell, orden de Fröhlich y paso de difusión conservativo
    fp_initial = purcell_factor(wavelength_m, q_factor, v_eff_m3, psi_fractal)
    target_fp = f_purcell_target if f_purcell_target is not None else (2.5 * fp_initial)
    o_f, d_kl = frohlich_order_and_kl(
        np.array([2.0, 0.5, 0.5], dtype=np.complex128),
        np.array([1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0]),
    )
    conc = np.array([1.0, 0.5, 0.0], dtype=np.float64)
    conc_next = reaction_diffusion_step_1d(
        conc,
        diffusivity_m2_s=1.0e-9,
        reaction_rate_mol_m3_s=np.zeros_like(conc),
        dx_m=1.0e-4,
        dt_s=1.0,
    )

    # 4. ALGMATH-04: optimización híbrida adimensional sobre escala normalizada de Q
    def cost_fn(theta: np.ndarray) -> float:
        fp_curr = purcell_factor(wavelength_m, q_factor * float(theta[0]), v_eff_m3, psi_fractal)
        return multiscale_objective(
            f_purcell=fp_curr,
            f_purcell_obj=target_fp,
            s21_complex=np.array([0.85 + 0.05j]),
            s21_obj=np.array([0.85 + 0.05j]),
            conservation_residuals=np.array([float(np.sum(conc_next) - np.sum(conc))]),
        )

    theta_opt, history, converged = hybrid_optimize(
        cost_fn,
        theta_init=np.array([1.0]),
        bounds=(np.array([0.1]), np.array([100.0])),
        lr=1.0,
        max_iter=300,
    )
    q_opt = q_factor * float(theta_opt[0])
    fp_optimized = purcell_factor(wavelength_m, q_opt, v_eff_m3, psi_fractal)

    # 5. ORQ-01: contraste contra cota experimental MICROSCOPE
    wep_check = check_microscope_wep_compatibility(predicted_wep_eta)

    return {
        "evidence_level": "MODELO_SIMULACION",
        "agents": {
            "ORQ-01": {"audit_ok": audit_ok, "audit_errors": audit_errors, "wep_check": wep_check},
            "QMETA-02": {
                "eps_real": float(np.real(eps[0])),
                "eps_imag": float(np.imag(eps[0])),
                "n_real": float(np.real(n_complex[0])),
                "v_ph_m_s": float(v_ph[0]),
                "fractal_node_density": rho_nodes,
                "hamiltonian_expectation": h_expectation,
            },
            "CHEMBIO-03": {
                "f_purcell_initial": fp_initial,
                "frohlich_order": o_f,
                "kl_divergence": d_kl,
                "mass_conserved": bool(np.isclose(np.sum(conc_next), np.sum(conc))),
            },
            "ALGMATH-04": {
                "q_optimized": q_opt,
                "f_purcell_optimized": fp_optimized,
                "f_purcell_target": target_fp,
                "cost_initial": history[0],
                "cost_final": history[-1],
                "converged": converged,
            },
            "BOT-GITHUB-05": {"precommit_status": "PASS" if audit_ok else "BLOCK"},
        },
    }
