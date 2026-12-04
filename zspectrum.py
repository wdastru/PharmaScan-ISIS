import sys
from typing import Any

import numpy as np
from scipy.interpolate import PchipInterpolator
from termcolor import colored

from config import METABOLITE_REGIONS
from constants import N_POINTS_FIT
from fitting import (
    constrained_lorentzian,
    constrained_sigmoid,
    estimate_constrained_lorentzian,
    estimate_constrained_sigmoid,
    spline_fit,
)


# ----------------------------------------------------------------------
# Integrali sulle regioni
# ----------------------------------------------------------------------
def compute_regions_integrals(x_fit: np.ndarray, y_fit: np.ndarray) -> dict[str, float]:
    """
    Calcola gli integrali di regione per tutte le regioni definite in METABOLITE_REGIONS.
    Aggiunge i valori esatti dei bordi (start, end) all'array x per una maggiore precisione.

    Parameters
    ----------
    x_fit : np.ndarray
        Array delle ascisse (ppm) della curva fitted.
    y_fit : np.ndarray
        Array delle ordinate (intensità normalizzate) della curva fitted.

    Returns
    -------
    Dict[str, float]
        Dizionario con chiavi i nomi delle regioni e valori gli integrali calcolati.
    """
    integrals = {}
    
    for name, region in METABOLITE_REGIONS.items():

        if region["ppm"] is not None and len(region["ppm"]) == 2:
            start, end = region["ppm"]
        else:
            print(colored(f"Region {name} is not defined properly. Aborting.", "red"))
            sys.exit(1)

        # Trova i punti all'interno dell'intervallo
        mask = (x_fit >= start) & (x_fit <= end)
        if not np.any(mask):
            integrals[name] = 0.0
            continue

        # Estrai i punti interni
        x_inside = x_fit[mask]
        y_inside = y_fit[mask]

        # Aggiungi il bordo sinistro se non è già presente
        if start not in x_inside:
            y_start = np.interp(start, x_fit, y_fit)
            x_inside = np.concatenate(([start], x_inside))
            y_inside = np.concatenate(([y_start], y_inside))

        # Aggiungi il bordo destro se non è già presente
        if end not in x_inside:
            y_end = np.interp(end, x_fit, y_fit)
            x_inside = np.concatenate((x_inside, [end]))
            y_inside = np.concatenate((y_inside, [y_end]))

        # Calcola l'integrale con il metodo dei trapezi
        area = np.trapezoid(y_inside, x_inside)
        integrals[name] = area

    return integrals

# ----------------------------------------------------------------------
# Pipeline per un singolo z-spectrum
# ----------------------------------------------------------------------
def process_zspectrum_and_integrals(max_vals, zero_corrected_ppm) -> dict[str, Any]:
    """Fit envelopes, spline, compute difference and integrals for one dataset."""
    
    # 2. Sort
    combined = list(zip(zero_corrected_ppm, max_vals))
    combined.sort()
    zero_corrected_ppm, y_raw_sorted = zip(*combined)
    zero_corrected_ppm = list(zero_corrected_ppm)
    y_raw_sorted = list(y_raw_sorted)

    # 3. Common grid
    x_fit_ppm = np.linspace(min(zero_corrected_ppm), max(zero_corrected_ppm), N_POINTS_FIT)

    # 4. Sigmoid envelope
    L, R, tau = estimate_constrained_sigmoid(zero_corrected_ppm, y_raw_sorted,
                                             fix_center=True, x0_fixed=0.0)
    y_sigmoid = constrained_sigmoid(x_fit_ppm, L, R, tau)
    sigmoid_env = {"L": L, "R": R, "tau": tau, "x": x_fit_ppm, "y": y_sigmoid,
                   "fit_label": f'Sigmoid (L={L:.3f}, R={R:.3f}, τ={tau:.3f})',
                   "fit_successful": True}

    # 5. Correct with sigmoid
    # Evaluate the sigmoid envelope EXACTLY at the experimental ppm points,
    # instead of sampling it on x_fit_ppm (200 points) and mapping each data
    # point to the nearest grid node. The previous approach introduced a
    # quantization error: when the number of saturation frequencies exceeded
    # N_POINTS_FIT, several data points shared the same envelope value, so
    # y_corrected was not exactly max_vals / sigmoid(ppm).
    #
    # Using the analytical formula at the actual data points guarantees that
    # y_corrected[i] == max_vals_sorted[i] / constrained_sigmoid(ppm_i, L, R, tau)
    # for every i, which is what a manual recomputation would produce.
    env_at_data = constrained_sigmoid(
        np.asarray(zero_corrected_ppm), L, R, tau, x0=0.0
    )
    y_corrected = [
        y_raw_sorted[i] / env_at_data[i]
        if abs(env_at_data[i]) > 1e-12
        else y_raw_sorted[i]
        for i in range(len(y_raw_sorted))
    ]

    # 6. Lorentzian envelope on corrected data
    A, gamma = estimate_constrained_lorentzian(zero_corrected_ppm, y_corrected)
    y_min = np.min(y_corrected)
    y_lorentzian = constrained_lorentzian(x_fit_ppm, A, gamma, y_min)
    lor_env = {"A": A, "gamma": gamma, "x": x_fit_ppm, "y": y_lorentzian,
               "fit_label": f'Lorentzian (A={A:.3f}, γ={gamma:.3f})',
               "fit_successful": True}

    # 7. Spline fit on corrected data
    spline_res = spline_fit(x=zero_corrected_ppm, y=y_corrected, x_fit=x_fit_ppm)
    if not spline_res.get("fit_successful", False):
        return {"integrals": {},
                "diff_x": None, "diff_y": None,
                "sigmoidal_envelope_results": sigmoid_env,
                "lorentzian_envelope_results": lor_env,
                "spline_fit_results": spline_res}

    # 8. Difference and integrals
    y_diff = lor_env["y"] - spline_res["y_fit"]
    integrals = compute_regions_integrals(x_fit_ppm, y_diff)

    return {
        "integrals": integrals,
        "diff_x": x_fit_ppm,
        "diff_y": y_diff,
        "sigmoidal_envelope_results": sigmoid_env,
        "lorentzian_envelope_results": lor_env,
        "spline_fit_results": spline_res,
        # ---- intermediate data for later averaging ----
        "zero_corrected_ppm": zero_corrected_ppm,
        "sigmoid_corrected": y_corrected,
        "A": A,
        "gamma": gamma,
        "y_min": y_min,
    }

# ----------------------------------------------------------------------
# Differenze replicate e griglia comune
# ----------------------------------------------------------------------
def build_common_ppm_grid(
    experiments: dict[str, Any],
    n_points: int = N_POINTS_FIT,
) -> np.ndarray:
    """
    Build a common ppm axis covering the intersection of the ranges
    spanned by all experiments in a group.

    Parameters
    ----------
    experiments : Dict[str, Any]
        Dictionary containing the experiments in the group. Each experiment
        must contain the 'zero_corrected_ppm' key (list of floats).

    n_points : int, optional
        Number of points in the grid (default = N_POINTS_FIT).

    Returns
    -------
    x_fit_ppm : np.ndarray
        1D array of equally spaced ppm values spanning the common
        range shared by all experiments.

    Raises
    ------
    ValueError
        If an experiment is missing 'zero_corrected_ppm', if the array
        is empty, or if the experiments do not share a valid ppm range.
    """

    if not experiments:
        raise ValueError("No experiments provided.")

    experiment_mins = []
    experiment_maxs = []

    for key, entry in experiments.items():
        ppm_list = entry.get("zero_corrected_ppm")

        if ppm_list is None:
            raise ValueError(
                f"Missing 'zero_corrected_ppm' for experiment '{key}'."
            )

        ppm_arr = np.asarray(ppm_list, dtype=float)

        if ppm_arr.size == 0:
            raise ValueError(
                f"'zero_corrected_ppm' for experiment '{key}' is empty."
            )

        if not np.all(np.isfinite(ppm_arr)):
            raise ValueError(
                f"'zero_corrected_ppm' for experiment '{key}' "
                "contains NaN or infinite values."
            )

        experiment_mins.append(float(np.min(ppm_arr)))
        experiment_maxs.append(float(np.max(ppm_arr)))

    # Limite inferiore comune: il maggiore tra tutti i minimi.
    common_min = max(experiment_mins)

    # Limite superiore comune: il minore tra tutti i massimi.
    common_max = min(experiment_maxs)

    if common_min >= common_max:
        raise ValueError(
            "Experiments do not share a valid ppm interval: "
            f"common_min={common_min}, common_max={common_max}."
        )

    return np.linspace(common_min, common_max, n_points)

def collect_replicate_differences(
    experiments: dict[str, Any],
    x_fit_ppm: np.ndarray | None = None,
    n_points: int = N_POINTS_FIT,
    compute_integrals: bool = True,
) -> dict[str, Any]:
    """
    Reconstruct the difference curve (Lorentzian – spline) for each replicate
    on a common ppm grid, then compute the mean and SEM.

    Also returns the mean ± SEM of the Lorentzian envelope, of the spline fit,
    and of the sigmoid-corrected z-spectrum, all sampled on the same x_fit_ppm
    grid. These are the quantities to be used when plotting group-level
    z-spectra and fits, so that everything stays on the corrected scale.

    Returns
    -------
    dict with keys:
        "x_fit_ppm" : np.ndarray
        "y_diff_mean", "sem_diff" : np.ndarray
        "mean_lorentzian", "mean_spline" : np.ndarray
        "mean_corrected", "sem_corrected" : np.ndarray
        "individual_diffs" : list of np.ndarray
        "integrals" : dict (if compute_integrals=True)
    """

    if x_fit_ppm is None:
        x_fit_ppm = build_common_ppm_grid(experiments, n_points=n_points)

    y_diff_common, y_lorentzian_common, y_spline_common, y_corrected_common = [], [], [], []
    for entry in experiments.values():
        ppm = np.asarray(entry["zero_corrected_ppm"])
        sig = np.asarray(entry["sigmoid_corrected"])
        A, gamma, y_min = entry["A"], entry["gamma"], entry["y_min"]

        y_corrected_common.append(PchipInterpolator(ppm, sig)(x_fit_ppm))
        y_lorentzian_common.append(constrained_lorentzian(x_fit_ppm, A, gamma, y_min))
        y_spline_common.append(PchipInterpolator(ppm, sig)(x_fit_ppm))
        y_diff_common.append(y_lorentzian_common[-1] - y_spline_common[-1])

    y_diff_arr      = np.array(y_diff_common)
    y_lorentzian_arr = np.array(y_lorentzian_common)
    y_spline_arr    = np.array(y_spline_common)
    y_corrected_arr  = np.array(y_corrected_common)
    n = len(y_diff_common)

    def _mean_sem(a):
        m = np.mean(a, axis=0)
        s = np.std(a, axis=0, ddof=1) / np.sqrt(n) if n > 1 else np.zeros_like(m)
        return m, s

    y_diff_mean,       y_diff_sem       = _mean_sem(y_diff_arr)
    y_lorentzian_mean, _              = _mean_sem(y_lorentzian_arr)
    y_spline_mean,     _              = _mean_sem(y_spline_arr)
    mean_corrected,  sem_corrected  = _mean_sem(y_corrected_arr)

    # punti dati originali (media sui replicati)
    first_key = next(iter(experiments))
    x_zero_corrected_ppm = np.asarray(experiments[first_key]["zero_corrected_ppm"])
    y_corrected_at_data = []
    for entry in experiments.values():
        ppm = np.asarray(entry["zero_corrected_ppm"])
        sc  = np.asarray(entry["sigmoid_corrected"])
        y_corrected_at_data.append(sc if np.array_equal(ppm, x_zero_corrected_ppm)
                                 else np.interp(x_zero_corrected_ppm, ppm, sc))
    y_corrected_mean, y_corrected_sem = _mean_sem(np.array(y_corrected_at_data))

    result = {
        "fit_x":                    x_fit_ppm,
        "y_diff_mean":              y_diff_mean,
        "y_diff_sem":               y_diff_sem,
        "y_lorentzian_mean":        y_lorentzian_mean,
        "y_spline_mean":            y_spline_mean,
        "y_corrected_mean":         mean_corrected,
        "y_corrected_sem":          sem_corrected,
        "x_data":                   x_zero_corrected_ppm,
        "y_corrected_at_data_mean": y_corrected_mean,
        "y_corrected_at_data_sem":  y_corrected_sem,
    }
    if compute_integrals:
        result["integrals_of_mean_curve"] = compute_regions_integrals(x_fit_ppm, y_diff_mean)

    return result
