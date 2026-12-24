"""Pruebas unitarias y de integración de coherencia dimensional, física, estructura e I/O.

Compatible tanto con `pytest` como con `python -m unittest`.
"""

from __future__ import annotations

import csv
import unittest
from pathlib import Path

import numpy as np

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
    parametric_hamiltonian,
)

ROOT = Path(__file__).resolve().parents[1]


class TestProyectoCuanticoMultiescala(unittest.TestCase):
    """Batería completa de verificación en modo simulación clásica."""

    def test_repo_audit_passes(self) -> None:
        ok, errors = run_audit(ROOT)
        self.assertTrue(ok, f"Auditoría falló: {errors}")

    def test_csv_si_units_and_no_confirmado(self) -> None:
        csv_path = ROOT / "data/parametros_simbolicos.csv"
        with csv_path.open("r", encoding="utf-8", newline="") as f:
            rows = list(csv.DictReader(f))
        self.assertGreaterEqual(len(rows), 13)
        for row in rows:
            self.assertNotEqual(row["unidad_si_o_adim"].strip(), "")
            if row["estado_evidencia"] == "NO_CONFIRMADO":
                self.assertEqual(row["valor_o_rango_simbolico"], "NO_CONFIRMADO")

    def test_ising_matrices_unitary(self) -> None:
        r_mat, f_mat = ising_braiding_matrices()
        self.assertTrue(np.allclose(r_mat.conj().T @ r_mat, np.eye(2)))
        self.assertTrue(np.allclose(f_mat.conj().T @ f_mat, np.eye(2)))

    def test_hamiltonian_hermiticity_and_spectral_bounds(self) -> None:
        theta = np.array([0.7, -1.2, 0.4], dtype=np.float64)
        h_mat = parametric_hamiltonian(theta)
        self.assertTrue(np.allclose(h_mat, h_mat.conj().T))
        eigvals = np.linalg.eigvalsh(h_mat)
        psi = np.array([1.0 + 0.5j, -0.3 + 0.8j], dtype=np.complex128)
        cost = expectation_cost(theta, psi)
        self.assertGreaterEqual(cost, float(eigvals[0]) - 1e-12)
        self.assertLessEqual(cost, float(eigvals[-1]) + 1e-12)

    def test_fractal_and_invalid_inputs(self) -> None:
        self.assertTrue(np.isclose(fractal_node_density(1.0, 2), PHI**2))
        self.assertTrue(np.isclose(expectation_cost(np.array([1.0, 0.0, 0.0])), 1.0))
        with self.assertRaises(ValueError):
            fractal_node_density(0.0, 2)
        with self.assertRaises(ValueError):
            expectation_cost(np.array([1.0, 0.0]))

    def test_purcell_scaling_and_arrhenius_limit(self) -> None:
        fp_base = purcell_factor(wavelength_m=1.55e-6, q_factor=1e4, v_eff_m3=1e-18, psi_fractal=1.5)
        fp_double_q = purcell_factor(wavelength_m=1.55e-6, q_factor=2e4, v_eff_m3=1e-18, psi_fractal=1.5)
        self.assertGreater(fp_base, 0.0)
        self.assertTrue(np.isclose(fp_double_q, 2.0 * fp_base))

        # Con alpha_cav = 0 debe recuperar exactamente Arrhenius: -DeltaEa / (k_B * T)
        delta_ea = 5.0e-20
        temp_k = 300.0
        k_b = 1.380649e-23
        ln_ratio = log_kinetic_modulation(
            f_purcell=fp_base,
            delta_ea_j=delta_ea,
            omega_c_rad_s=1.2e15,
            temperature_k=temp_k,
            alpha_cav=0.0,
        )
        self.assertTrue(np.isclose(ln_ratio, -delta_ea / (k_b * temp_k)))

    def test_frohlich_equilibrium_and_nonequilibrium(self) -> None:
        eq = np.array([1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0])
        amps_eq = np.array([1.0, 1.0, 1.0], dtype=np.complex128)
        o_eq, kl_eq = frohlich_order_and_kl(amps_eq, eq)
        self.assertTrue(np.isclose(o_eq, 1.0 / 3.0))
        self.assertTrue(np.isclose(kl_eq, 0.0, atol=1e-12))

        amps_cond = np.array([3.0, 0.2, 0.2], dtype=np.complex128)
        o_cond, kl_cond = frohlich_order_and_kl(amps_cond, eq)
        self.assertGreater(o_cond, o_eq)
        self.assertLessEqual(o_cond, 1.0)
        self.assertGreater(kl_cond, 0.0)

    def test_reaction_diffusion_conservation_and_cfl_guard(self) -> None:
        conc = np.array([1.0, 0.5, 0.2, 0.0], dtype=np.float64)
        rate = np.zeros_like(conc)
        initial_mass = float(np.sum(conc))
        current = conc.copy()
        for _ in range(25):
            current = reaction_diffusion_step_1d(
                current, diffusivity_m2_s=1e-9, reaction_rate_mol_m3_s=rate, dx_m=1e-4, dt_s=1.0
            )
            self.assertTrue(np.all(current >= 0.0))
        self.assertTrue(np.isclose(np.sum(current), initial_mass))

        with self.assertRaises(ValueError):
            reaction_diffusion_step_1d(conc, diffusivity_m2_s=1.0, reaction_rate_mol_m3_s=rate, dx_m=1e-3, dt_s=1.0)

    def test_hybrid_optimizer_converges_within_bounds(self) -> None:
        def obj(x: np.ndarray) -> float:
            return multiscale_objective(
                f_purcell=float(x[0]),
                f_purcell_obj=10.0,
                s21_complex=np.array([0.8 + 0.1j]),
                s21_obj=np.array([0.8 + 0.1j]),
                conservation_residuals=np.array([0.0]),
            )

        theta_opt, hist, converged = hybrid_optimize(
            obj,
            theta_init=np.array([4.0]),
            bounds=(np.array([1.0]), np.array([20.0])),
            lr=0.5,
            tol_x=1e-5,
            tol_j=1e-7,
            max_iter=500,
        )
        self.assertTrue(converged)
        self.assertLess(hist[-1], hist[0])
        self.assertGreaterEqual(theta_opt[0], 1.0)
        self.assertLessEqual(theta_opt[0], 20.0)
        self.assertLess(abs(theta_opt[0] - 10.0), 1e-2)

    def test_end_to_end_realizable_simulation_pipeline(self) -> None:
        """Flujo completo integrado: Purcell -> Fröhlich -> Difusión -> Optimización."""
        fp = purcell_factor(wavelength_m=1.55e-6, q_factor=5e3, v_eff_m3=2e-18, psi_fractal=1.2)
        o_f, d_kl = frohlich_order_and_kl(
            np.array([2.0, 0.5, 0.5], dtype=np.complex128),
            np.array([1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0]),
        )
        conc = reaction_diffusion_step_1d(
            np.array([1.0, 0.4, 0.1]),
            diffusivity_m2_s=1e-9,
            reaction_rate_mol_m3_s=np.zeros(3),
            dx_m=1e-4,
            dt_s=0.5,
        )
        self.assertGreater(fp, 0.0)
        self.assertGreater(d_kl, 0.0)
        self.assertGreater(o_f, 0.0)
        self.assertTrue(np.isclose(np.sum(conc), 1.5))


if __name__ == "__main__":
    unittest.main()
