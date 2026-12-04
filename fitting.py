"""
fitting.py
Funzioni di fitting: spline, lorentziana vincolata, sigmoide vincolata.
"""

from typing import Any

import numpy as np
from scipy.interpolate import PchipInterpolator
from scipy.optimize import minimize, minimize_scalar
from termcolor import colored

from constants import N_POINTS_FIT


def spline_fit(
    x,
    y,
    x_fit=None,
    n_points=N_POINTS_FIT,
) -> dict[str, Any]:
    """
    Fit the data using a shape-preserving PCHIP interpolator.

    Parameters
    ----------
    x, y : array-like
        Data points.
    x_fit : array-like, optional
        Pre-computed x values for the fitted curve.
        If None, generate with np.linspace.
    n_points : int
        Number of fitted points when x_fit is None.

    Returns
    -------
    dict[str, Any]
        Input data, fitted coordinates, label, and fit status.
    """
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)

    fit_successful = False
    y_fit = None
    fit_label = ""

    # Validate inputs before calling PchipInterpolator.
    if x.ndim != 1 or y.ndim != 1:
        print("Spline fit failed: x and y must be 1D arrays.")

    elif x.size != y.size:
        print(
            "Spline fit failed: x and y must have the same length."
        )

    elif x.size < 2:
        print(
            "Spline fit failed: at least two data points are required."
        )

    elif not np.all(np.isfinite(x)) or not np.all(np.isfinite(y)):
        print(
            "Spline fit failed: x and y must contain only finite values."
        )

    elif not np.all(np.diff(x) > 0):
        print(
            "Spline fit failed: x must be strictly increasing."
        )

    else:
        if x_fit is None:
            x_fit = np.linspace(
                x[0],
                x[-1],
                n_points,
            )
        else:
            x_fit = np.asarray(x_fit, dtype=float)

        if x_fit.ndim != 1:
            print(
                "Spline fit failed: x_fit must be a 1D array."
            )

        elif not np.all(np.isfinite(x_fit)):
            print(
                "Spline fit failed: x_fit contains non-finite values."
            )

        else:
            spline = PchipInterpolator(x, y)
            y_fit = spline(x_fit)

            fit_successful = True
            fit_label = "Spline Fit"

    return {
        "x": x,
        "y": y,
        "x_fit": x_fit,
        "y_fit": y_fit,
        "fit_label": fit_label,
        "fit_successful": fit_successful,
    }

def constrained_lorentzian(x, A, gamma, y_min):
    if gamma == 0.0:
        return np.full_like(x, A)
    return A - (A - y_min) * gamma**2 / (gamma**2 + x**2)

def _gamma_upper_bound(A, x, y, y_min):
    """Upper bound for gamma such that the Lorentzian stays ≥ y_min at all data points."""
    gamma_max = np.inf
    for xi, yi in zip(x, y):
        if xi == 0.0 or yi == 0.0 or yi <= y_min:
            continue
        bound_sq = (A - yi) / (yi - y_min) * xi**2
        if bound_sq <= 0:
            return 0.0
        gamma_max = min(gamma_max, np.sqrt(bound_sq))
    return gamma_max

def estimate_constrained_lorentzian(x_data, y_data):
    x = np.asarray(x_data)
    y = np.asarray(y_data)
    y_min = np.min(y)
    y_max = np.max(y)
    if y_max == y_min:
        return y_max, 0.0

    upper_A = y_max + 5 * (y_max - y_min)

    def error_for_A(A):
        if A < y_max:
            return np.inf
        gamma_max = _gamma_upper_bound(A, x, y, y_min)
        if gamma_max <= 0.0:
            return np.inf

        def mse(gamma):
            if gamma == 0.0:
                y_pred = np.full_like(x, A)
            else:
                y_pred = A - (A - y_min) * gamma**2 / (gamma**2 + x**2)
            return np.sum((y_pred - y)**2)

        return minimize_scalar(mse, bounds=(0.0, gamma_max), method="bounded").fun

    res_A = minimize_scalar(error_for_A, bounds=(y_max, upper_A), method="bounded")
    best_A = res_A.x

    gamma_max = _gamma_upper_bound(best_A, x, y, y_min)
    if gamma_max <= 0.0:
        return best_A, 0.0

    def mse(gamma):
        if gamma == 0.0:
            y_pred = np.full_like(x, best_A)
        else:
            y_pred = best_A - (best_A - y_min) * gamma**2 / (gamma**2 + x**2)
        return np.sum((y_pred - y)**2)

    best_gamma = minimize_scalar(mse, bounds=(0.0, gamma_max), method="bounded").x
    return best_A, best_gamma

def constrained_sigmoid(x, L, R, tau, x0=0.0):
    if tau <= 0:
        raise ValueError(
            f"constrained_sigmoid requires tau > 0, got tau={tau}. "
            f"Use estimate_constrained_sigmoid, which enforces tau >= 1e-6."
        )
    return R + (L - R) / (1.0 + np.exp(-(x - x0) / tau))

def estimate_constrained_sigmoid(x_data, y_data, x0=0.0):
    """
    Fit a constrained sigmoid envelope to the data.

    The model is
        y = R + (L - R) / (1 + exp(-(x - x0) / tau))
    with L, R >= 0 and the additional constraint that the model
    stays above every data point. The center x0 is fixed; only
    L, R, and tau are optimized.

    Parameters
    ----------
    x_data, y_data : array-like
        Data points. Must be non-empty, same shape, and contain only
        finite values.
    x0 : float
        Fixed sigmoid center, in the same units as x_data.

    Returns
    -------
    tuple[float, float, float]
        (L_opt, R_opt, tau_opt).
    """
    x = np.asarray(x_data, dtype=float)
    y = np.asarray(y_data, dtype=float)

    if x.size == 0 or y.size == 0:
        raise ValueError("x_data and y_data must be non-empty.")
    if x.shape != y.shape:
        raise ValueError(
            f"x_data and y_data must have the same shape, "
            f"got {x.shape} and {y.shape}."
        )
    if not np.all(np.isfinite(x)) or not np.all(np.isfinite(y)):
        raise ValueError("x_data and y_data must contain only finite values.")

    def solve_LR_for_tau(tau):
        z = 1.0 / (1.0 + np.exp(-(x - x0) / tau))

        def mse(params):
            L, R = params
            y_pred = L * z + R * (1 - z)
            return np.sum((y_pred - y) ** 2)

        constraints = []
        for i in range(len(x)):
            A_i = np.array([z[i], 1 - z[i]])
            b_i = y[i]
            constraints.append({
                'type': 'ineq',
                'fun': lambda p, A=A_i, b=b_i: A[0] * p[0] + A[1] * p[1] - b,
            })

        mask_left = x > x0
        mask_right = x < x0
        L0 = np.max(y[mask_right]) if np.any(mask_right) else np.max(y)
        R0 = np.max(y[mask_left]) if np.any(mask_left) else np.max(y)

        res = minimize(
            mse, [L0, R0], method='SLSQP',
            constraints=constraints,
            bounds=[(0, None), (0, None)],
            options={'maxiter': 1000},
        )
        if res.success:
            return res.x[0], res.x[1], res.fun

        L = R = np.max(y)
        return L, R, np.sum((np.full_like(y, L) - y) ** 2)

    def objective_tau(tau):
        if tau <= 0:
            return np.inf
        _, _, err = solve_LR_for_tau(tau)
        return err

    tau_min = 1e-6
    x_range = float(np.ptp(x))

    if x_range <= 0.0:
        # All x points coincide: the sigmoid reduces to a constant, so
        # tau is not identifiable. Use a tiny positive tau (~step) and
        # let solve_LR_for_tau fit L and R. This avoids an inverted
        # bounds error in minimize_scalar.
        tau_opt = tau_min
        print(colored(
            f"Warning: x has zero range; using fallback tau={tau_opt:.2e}.",
            "yellow", attrs=["bold"],
        ))
        L_opt, R_opt, _ = solve_LR_for_tau(tau_opt)
        return L_opt, R_opt, tau_opt

    # Defensive guard: tau_max must be strictly greater than tau_min,
    # even for extremely small (but non-zero) x_range.
    tau_max = max(x_range * 10.0, tau_min * 10.0)

    res_tau = minimize_scalar(
        objective_tau, bounds=(tau_min, tau_max), method='bounded',
    )
    if res_tau.success:
        tau_opt = float(res_tau.x)
    else:
        tau_opt = x_range / 4.0
        print(colored(
            f"Warning: optimization for tau failed, using fallback tau={tau_opt:.4f}",
            "yellow", attrs=["bold"],
        ))

    L_opt, R_opt, _ = solve_LR_for_tau(tau_opt)

    return L_opt, R_opt, tau_opt
