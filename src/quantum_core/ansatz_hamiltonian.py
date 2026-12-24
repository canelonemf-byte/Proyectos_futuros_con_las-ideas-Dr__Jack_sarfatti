"""Definición simbólica/numérica de H(theta) y trenzado topológico en modo simulación.

Nivel de evidencia:
- [HECHO]: Álgebra unitaria de trenzado de Ising y expansión de Magnus.
- [MODELO]: Escalamiento fractal con proporción áurea phi.
- [NO_CONFIRMADO]: Parámetros de hardware cuántico real (T_2, n_q).
"""

from __future__ import annotations

import numpy as np

PHI: float = (1.0 + np.sqrt(5.0)) / 2.0  # [HECHO] Razón áurea


def ising_braiding_matrices() -> tuple[np.ndarray, np.ndarray]:
    """Retorna las matrices unitarias R y F para aniones de Ising [HECHO]."""
    r_mat = np.array(
        [[np.exp(1j * np.pi / 8.0), 0.0], [0.0, np.exp(-3j * np.pi / 8.0)]],
        dtype=np.complex128,
    )
    f_mat = (1.0 / np.sqrt(2.0)) * np.array(
        [[1.0, 1.0], [1.0, -1.0]],
        dtype=np.complex128,
    )
    return r_mat, f_mat


def fractal_node_density(s_0: float, k_iter: int) -> float:
    """Calcula la densidad de nodos fractal rho_nodos = (s_0 * phi)^k [MODELO].

    Args:
        s_0: Escala espacial base [m] o adimensional normalizada.
        k_iter: Nivel de iteración fractal (entero >= 0).
    """
    if s_0 <= 0.0 or k_iter < 0:
        raise ValueError("s_0 debe ser > 0 y k_iter >= 0.")
    return float((s_0 * PHI) ** k_iter)


def parametric_hamiltonian(theta: np.ndarray) -> np.ndarray:
    """Construye un Hamiltoniano hermítico parametrizado 2x2 en modo simulación [MODELO].

    Args:
        theta: Vector de parámetros adimensionales [theta_0, theta_1, theta_2].
    """
    if theta.shape[0] < 3:
        raise ValueError("theta requiere al menos 3 parámetros.")
    sigma_x = np.array([[0.0, 1.0], [1.0, 0.0]], dtype=np.complex128)
    sigma_y = np.array([[0.0, -1j], [1j, 0.0]], dtype=np.complex128)
    sigma_z = np.array([[1.0, 0.0], [0.0, -1.0]], dtype=np.complex128)
    return theta[0] * sigma_z + theta[1] * sigma_x + theta[2] * sigma_y


def expectation_cost(theta: np.ndarray, state: np.ndarray | None = None) -> float:
    """Evalúa <psi|H(theta)|psi> en simulador clásico [MODELO]."""
    h_mat = parametric_hamiltonian(theta)
    if state is None:
        psi = np.array([1.0, 0.0], dtype=np.complex128)
    else:
        norm = np.linalg.norm(state)
        if norm == 0.0:
            raise ValueError("El vector de estado no puede ser nulo.")
        psi = state / norm
    val = np.vdot(psi, h_mat @ psi)
    return float(np.real(val))
