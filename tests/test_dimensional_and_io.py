"""Pruebas unitarias de coherencia dimensional, estructura e I/O."""

from __future__ import annotations

import csv
from pathlib import Path

import numpy as np
import pytest

from algorithms.hybrid_optimizer import hybrid_optimize, multiscale_objective
from bots.repo_auditor import run_audit
from chem_bio_meta.coupled_models import (
    frohlich_order_and_kl,
    log_kinetic_modulation,
    purcell_factor,
    reaction_diffusion_step_1d,
)
from quantum_core.ansatz_hamiltonian import (
    PHI,
    expectation_cost,
    fractal_node_density,
    ising_braiding_matrices,
)

ROOT = Path(__file__).resolve().parents[1]


def test_repo_audit_passes() -> None:
    ok, errors = run_audit(ROOT)
    assert ok, f"Auditoría falló: {errors}"


def test_csv_si_units_and_no_confirmado() -> None:
    csv_path = ROOT / "data/parametros_simbolicos.csv"
    with csv_path.open("r", encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) >= 13
    for row in rows:
        assert row["unidad_si_o_adim"].strip() != ""
        if row["estado_evidencia"] == "NO_CONFIRMADO":
            assert row["valor_o_rango_simbolico"] == "NO_CONFIRMADO"


def test_ising_matrices_unitary() -> None:
    r_mat, f_mat = ising_braiding_matrices()
    assert np.allclose(r_mat.conj().T @ r_mat, np.eye(2))
    assert np.allclose(f_mat.conj().T @ f_mat, np.eye(2))


def test_fractal_and_hamiltonian_simulation() -> None:
    assert np.isclose(fractal_node_density(1.0, 2), PHI**2)
    cost = expectation_cost(np.array([1.0, 0.0, 0.0]))
    assert np.isclose(cost, 1.0)


def test_purcell_and_frohlich_validation() -> None:
    fp = purcell_factor(wavelength_m=1.55e-6, q_factor=1e4, v_eff_m3=1e-18, psi_fractal=1.5)
    assert fp > 0.0
    ln_ratio = log_kinetic_modulation(
        f_purcell=fp,
        delta_ea_j=5.0e-20,
        omega_c_rad_s=1.2e15,
        temperature_k=300.0,
        alpha_cav=0.0,
    )
    assert ln_ratio < 0.0

    amps = np.array([2.0, 0.5, 0.5], dtype=np.complex128)
    eq = np.array([1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0])
    o_f, d_kl = frohlich_order_and_kl(amps, eq)
    assert 0.0 < o_f <= 1.0
    assert d_kl >= 0.0


def test_reaction_diffusion_cfl_guard() -> None:
    conc = np.array([1.0, 0.5, 0.0], dtype=np.float64)
    rate = np.zeros_like(conc)
    out = reaction_diffusion_step_1d(conc, diffusivity_m2_s=1e-9, reaction_rate_mol_m3_s=rate, dx_m=1e-4, dt_s=1.0)
    assert np.isclose(np.sum(out), np.sum(conc))
    with pytest.raises(ValueError):
        reaction_diffusion_step_1d(conc, diffusivity_m2_s=1.0, reaction_rate_mol_m3_s=rate, dx_m=1e-3, dt_s=1.0)


def test_hybrid_optimizer_converges() -> None:
    def obj(x: np.ndarray) -> float:
        return multiscale_objective(
            f_purcell=float(x[0]),
            f_purcell_obj=10.0,
            s21_complex=np.array([0.8 + 0.1j]),
            s21_obj=np.array([0.8 + 0.1j]),
            conservation_residuals=np.array([0.0]),
        )

    theta_opt, hist, _ = hybrid_optimize(
        obj,
        theta_init=np.array([4.0]),
        bounds=(np.array([1.0]), np.array([20.0])),
        lr=1.0,
        max_iter=200,
    )
    assert hist[-1] < hist[0]
    assert abs(theta_opt[0] - 10.0) < 1.0
