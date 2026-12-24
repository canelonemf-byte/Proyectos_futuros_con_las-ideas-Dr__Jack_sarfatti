"""Bucle híbrido de optimización inversa con regularización logarítmica [MODELO]."""

from __future__ import annotations

from collections.abc import Callable
import numpy as np


def multiscale_objective(
    f_purcell: float,
    f_purcell_obj: float,
    s21_complex: np.ndarray,
    s21_obj: np.ndarray,
    conservation_residuals: np.ndarray,
    weights: tuple[float, float, float] = (1.0, 1.0, 1.0),
) -> float:
    """Evalúa J(theta) con término logarítmico, espectral complejo y conservación [MODELO]."""
    if f_purcell <= 0.0 or f_purcell_obj <= 0.0:
        raise ValueError("f_purcell y f_purcell_obj deben ser > 0.")
    w1, w2, w3 = weights
    term_log = w1 * float(abs(np.log(f_purcell / f_purcell_obj)) ** 2)
    term_spec = w2 * float(np.sum(np.abs(s21_complex - s21_obj) ** 2))
    term_cons = w3 * float(np.sum(np.abs(conservation_residuals) ** 2))
    return term_log + term_spec + term_cons


def hybrid_optimize(
    cost_fn: Callable[[np.ndarray], float],
    theta_init: np.ndarray,
    bounds: tuple[np.ndarray, np.ndarray],
    lr: float = 0.5,
    tol_x: float = 1e-6,
    tol_j: float = 1e-8,
    max_iter: int = 200,
) -> tuple[np.ndarray, list[float], bool]:
    """Descenso de gradiente proyectado con paso adaptativo (Maestro_Multiescala) [MODELO]."""
    theta = np.array(theta_init, dtype=np.float64)
    low, high = bounds
    history: list[float] = [float(cost_fn(theta))]
    eps = 1e-6
    converged = False
    step_lr = lr

    for _ in range(max_iter):
        grad = np.zeros_like(theta)
        for i in range(theta.shape[0]):
            step = np.zeros_like(theta)
            step[i] = eps
            grad[i] = (
                cost_fn(np.clip(theta + step, low, high))
                - cost_fn(np.clip(theta - step, low, high))
            ) / (2.0 * eps)

        grad_norm = float(np.linalg.norm(grad))
        if grad_norm < tol_x:
            converged = True
            break

        # Búsqueda lineal con retroceso para garantizar descenso monótono
        local_lr = step_lr
        theta_next = np.clip(theta - local_lr * grad, low, high)
        j_next = float(cost_fn(theta_next))
        while j_next > history[-1] and local_lr > 1e-8:
            local_lr *= 0.5
            theta_next = np.clip(theta - local_lr * grad, low, high)
            j_next = float(cost_fn(theta_next))

        # Acelerar suavemente si la curvatura es muy plana
        if j_next < history[-1] and local_lr == step_lr:
            step_lr = min(step_lr * 1.25, 50.0)
        else:
            step_lr = local_lr

        dx = float(np.linalg.norm(theta_next - theta))
        dj = abs(j_next - history[-1])
        theta = theta_next
        history.append(j_next)

        if dx < tol_x and dj < tol_j:
            converged = True
            break

    return theta, history, converged
