"""
processing.py
Elaborazione dei dati: ricerca massimi, correzione frequenze,
integrali, pipeline z-spectrum, statistiche di gruppo.
"""

import numpy as np
import nmrglue as ng
import matplotlib.pyplot as plt
from pyparsing import line
from scipy.interpolate import PchipInterpolator
from scipy import stats
from typing import List, Optional, Tuple, Dict, Any
from termcolor import colored

from constants import N_POINTS_FIT, get_default_visibility
from config import METABOLITE_REGIONS, save_config
from fitting import (
    spline_fit,
    constrained_lorentzian,
    constrained_sigmoid,
    estimate_constrained_lorentzian,
    estimate_constrained_sigmoid,
)
from data_io import _read_bruker_parameters, load_spectra, rebuild_unit_conversion
from plotting import plot_spectra, plot_z_spectrum, group_color
from utils import ask_user_for_ppm_range

# ----------------------------------------------------------------------
# Ricerca massimi e normalizzazione
# ----------------------------------------------------------------------
def find_maximum(arr: np.ndarray,
               start: Optional[int] = None,
               end: Optional[int] = None) -> Tuple[float, int]:
    """
    Find the maximum value and its index in a slice of the array.

    Parameters
    ----------
    arr : np.ndarray
        1D array to search.
    start : Optional[int], default None
        Start index (inclusive). If None, starts at 0.
    end : Optional[int], default None
        End index (exclusive). If None or > len(arr), uses len(arr).

    Returns
    -------
    Tuple[float, int]
        (maximum value, index of the maximum in the original array).
    """
    if start is None:
        start = 0
    if end is None or end > len(arr):
        end = len(arr)
    sub_arr = arr[start:end]
    max_val = sub_arr.max()
    max_idx = sub_arr.argmax() + start
    return float(max_val), int(max_idx)

def find_max_vals(spectra, start_idx, end_idx):
    max_vals: List[float] = []
    max_indexes: List[int] = []
    global_max: float = float('-inf')
    global_min: float = float('inf')
    val: float = 0.0
    idx: int = 0
    for exp_idx, spec in spectra.items():
        val, idx = find_maximum(np.real(spec), start=start_idx, end=end_idx)
        if val > global_max:
            global_max = val
        if val < global_min:
            global_min = val
        max_vals.append(val)
        max_indexes.append(idx)
    
    return max_vals, max_indexes, global_max, global_min

def normalize_max_vals(max_vals, global_max, global_min):
    for i in range(len(max_vals)):
        max_vals[i] = (max_vals[i] - global_min) / (global_max - global_min) if global_max > global_min else 0.0
    return max_vals

# ----------------------------------------------------------------------
# Conversione ppm / indice
# ----------------------------------------------------------------------
def ppm_to_index(uc: Any, user_ppm: float) -> int:
    """
    Convert a ppm value to the nearest index on the frequency axis.
    If user_ppm is outside the spectrum, a warning is printed but the
    nearest valid index is still returned.

    Parameters
    ----------
    uc : nmrglue unit conversion object
        Obtained from uc_from_udic.
    user_ppm : float
        Desired ppm value.

    Returns
    -------
    int
        Corresponding index.
    """
    ppm_axis = uc.ppm_scale()
    if user_ppm < ppm_axis.min() or user_ppm > ppm_axis.max():
        print(colored(
            f"Warning: ppm {user_ppm} is outside the spectrum range "
            f"({ppm_axis.min():.2f} - {ppm_axis.max():.2f}). Using the nearest point.",
            'yellow'
        ))
    return int(np.abs(ppm_axis - user_ppm).argmin())

# ----------------------------------------------------------------------
# Correzione frequenze di saturazione
# ----------------------------------------------------------------------
def replace_zero_delta(sat_trans_hz, delta):
    """
    Replaces the delta value at the position whose sat_trans_hz is
    closest to 0.0 with the mean of delta values corresponding to the
    smallest positive and smallest negative sat_trans_hz values.
    """
    if len(sat_trans_hz) != len(delta):
        raise ValueError("Both lists must have the same length")
    
    # Find the index of the value closest to 0.0. Exact 0.0 is not
    # guaranteed: the on-resonance frequency depends on how the
    # acquisition parameters express the offset, and floating-point
    # round-trips can leave it as e.g. 1e-15 or 1e-3.
    abs_vals = np.abs(np.asarray(sat_trans_hz, dtype=float))
    zero_idx = int(np.argmin(abs_vals))
    if abs_vals[zero_idx] > 1e-6:
        print(colored(
            f"Warning: no saturation frequency near 0 Hz "
            f"(closest is {sat_trans_hz[zero_idx]:.6f} Hz). "
            f"Using the closest point as the on-resonance reference.",
            "yellow"
        ))

    # Find smallest positive and smallest negative values (excluding 0.0)
    min_positive_val = float('inf')
    min_negative_val = float('-inf')
    min_positive_idx = None
    min_negative_idx = None
    
    for idx, val in enumerate(sat_trans_hz):
        if idx == zero_idx:
            continue
        if val > 0 and val < min_positive_val:
            min_positive_val = val
            min_positive_idx = idx
        elif val < 0 and val > min_negative_val:
            min_negative_val = val
            min_negative_idx = idx
    
    # Calculate the mean of their corresponding delta values
    mean_delta = (delta[min_positive_idx] + delta[min_negative_idx]) / 2
    
    # Create a new delta list with the replacement
    new_delta = delta.copy()
    new_delta[zero_idx] = mean_delta

    new_delta = [d - mean_delta for d in new_delta]
    
    return new_delta

def correct_sat_frequencies(sat_trans_hz, max_indexes, work_offset_hz, uc, bf1):
    sat_trans_f1_ppm = [0.0] * len(sat_trans_hz)

    freq = [0.0] * len(sat_trans_hz)
    delta = [0.0] * len(sat_trans_hz)
    for i, (st_hz, idx) in enumerate(zip(sat_trans_hz, max_indexes)):
        freq[i] = uc.hz(idx)
        delta[i] = work_offset_hz[0] - freq[i]
  
    delta = replace_zero_delta(sat_trans_hz, delta)

    for i, (st_hz, idx) in enumerate(zip(sat_trans_hz, max_indexes)):
        sat_trans_hz[i] += delta[i]

    sat_trans_f1_ppm = [f / bf1 for f in sat_trans_hz]

    return sat_trans_f1_ppm

# ----------------------------------------------------------------------
# Integrali sulle regioni
# ----------------------------------------------------------------------
def compute_regions_integrals(x_fit: np.ndarray, y_fit: np.ndarray) -> Dict[str, float]:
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
            exit(1)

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

def prepare_spectra(
    data: np.ndarray,
    dic: dict,
    n_exp: int,
    lb_Hz: float = 0.005,
) -> Dict[int, np.ndarray]:
    """
    Digital filter removal, zero-fill, EM apodization, FFT.

    Returns UN-REVERSED, UN-PHASED complex spectra, one per experiment.

    IMPORTANT: the returned arrays are NOT reversed. The reversal
    (::-1) is applied in phase_spectra_auto() and, for manual phasing,
    must be applied by the caller BEFORE ps(), so that p1 has the
    visual sign of the displayed axis.
    """
    def _next_power_of_2(n):
        if n < 1:
            return 1
        return 1 << (n - 1).bit_length()

    lb = lb_Hz / dic.copy().get("acqus", {}).get("SW_h", 1.0)
    unphased: Dict[int, np.ndarray] = {}
    for exp_idx in range(n_exp):
        fid = data[exp_idx, :]
        fid = ng.bruker.remove_digital_filter(dic, data=fid)
        fid_zf = ng.proc_base.zf_size(fid, size=_next_power_of_2(len(fid)))
        fid_apod = ng.proc_base.em(fid_zf, lb)
        unphased[exp_idx] = ng.proc_base.fft(fid_apod)
    return unphased

def phase_spectra_auto(
    unphased: Dict[int, np.ndarray],
) -> Tuple[
    Dict[int, np.ndarray],
    Dict[int, str],
    Dict[int, dict]
]:
    """
    Auto-phase via autops(fn='acme') with fallbacks, then reverse.

    Fallback order:
        'acme' -> 'peak_minima' -> no phasing (p0=p1=0).

    Returns
    -------
    phased : dict
        Display-oriented (reversed) phased spectra.

    modes : dict
        Phasing mode for each experiment:
        'auto' | 'auto_fallback'.

    phase_params : dict
        Optimized p0 and p1 values (degrees) for each experiment.
    """

    phased: Dict[int, np.ndarray] = {}
    modes: Dict[int, str] = {}
    phase_params: Dict[int, dict] = {}

    for exp_idx, spectrum in unphased.items():

        try:
            # Primary automatic phasing: ACME
            s, phases = ng.proc_autophase.autops(
                spectrum,
                fn="acme",
                return_phases=True
            )

            modes[exp_idx] = "auto"

        except Exception:
            try:
                # Fallback: peak minima
                s, phases = ng.proc_autophase.autops(
                    spectrum,
                    fn="peak_minima",
                    return_phases=True
                )

                modes[exp_idx] = "auto_fallback"

            except Exception:
                # Final fallback: no phasing
                s = spectrum
                phases = (0.0, 0.0)

                modes[exp_idx] = "auto_fallback"

        # Extract optimized phase parameters
        p0, p1 = phases

        # Reverse spectrum for display
        phased[exp_idx] = s[::-1]

        # Store original autophase parameters
        phase_params[exp_idx] = {
            "p0": float(p0),
            "p1": float(p1),
        }

    return phased, modes, phase_params

def process_spectra(
    data: np.ndarray,
    dic: dict,
    n_exp: int,
    lb_Hz: float = 0.005,
) -> Dict[int, np.ndarray]:
    """
    Backward-compat wrapper: prepare + auto-phase. Output identical to
    the pre-split process_spectra().
    """
    phased, _, _ = phase_spectra_auto(prepare_spectra(data, dic, n_exp, lb_Hz))
    return phased

def _process_bruker_folder(
    entry,
    source_type,
    label,
    config,
    config_name,
    group_meta,
    experiments,
    groups,
    state,
    group_spectra_to_plot,
    is_first_folder_of_first_group,
):
    """
    Process one Bruker folder (pv or ts) through the full pipeline.

    Mutates, by design:
      - group_meta[label]["work_offset_hz"]   (first folder only)
      - group_spectra_to_plot                 (appends current folder's spectra)
      - state["ppm_missing"/"start_ppm"/"end_ppm"]  (interactive ppm-range branch)
      - config["ppm_missing"/"start_ppm"/"end_ppm"] (persisted via save_config)

    Returns
    -------
    (folder_name_short, experiment_entry)
        The caller is responsible for `experiments[folder_name_short] = experiment_entry`.
    """
    lb_Hz = config["lb_Hz"]

    base_name = f"{entry.parent.name[:12]}…{entry.parent.name[-12:]}-{entry.stem}"
    folder_name_short = base_name
    counter = 1
    while folder_name_short in experiments:
        folder_name_short = f"{base_name}_{counter}"
        counter += 1

    sat_trans_hz, work_offset_hz = _read_bruker_parameters(entry, source_type)

    if group_meta[label].get("work_offset_hz") is None:
        group_meta[label]["work_offset_hz"] = work_offset_hz
    else:
        # Compare with tolerance: SFO1 values differ only in the last few
        # decimal digits between replicates of the same experiment
        # (float parsing noise, rtol ~ 1e-8). rtol=1e-6 is ~30x above noise.
        if not np.allclose(
            group_meta[label]["work_offset_hz"], work_offset_hz,
            rtol=1e-6, atol=1e-6
        ):
            print(colored(
                f"Warning: different work_offset in group '{label}' "
                f"(prev={group_meta[label]['work_offset_hz']}, "
                f"new={work_offset_hz})",
                "yellow"
            ))

    dic, data, uc, _, n_exp, bf1 = load_spectra(entry)

    unphased = prepare_spectra(
        data,
        dic,
        n_exp,
        lb_Hz=lb_Hz
    )

    if not unphased:
        raise ValueError(
            f"No processed spectra were generated for '{entry}'."
        )

    # All spectra from the same Bruker dataset are expected to have
    # the same size after digital-filter removal and zero-filling.
    processed_sizes = {
        len(spectrum)
        for spectrum in unphased.values()
    }

    if len(processed_sizes) != 1:
        raise ValueError(
            "Processed spectra have inconsistent lengths: "
            f"{sorted(processed_sizes)}."
        )

    n_processed = processed_sizes.pop()

    # Rebuild UC and ppm axis AFTER zero-filling, using the actual
    # processed spectrum size.
    uc, ppm_axis = rebuild_unit_conversion(
        uc,
        n_processed,
    )

    # Validate the rebuilt axis, not the original one.
    if len(ppm_axis) != n_processed:
        raise RuntimeError(
            "Internal ppm-axis mismatch after zero-filling: "
            f"ppm_axis={len(ppm_axis)}, "
            f"processed_spectrum={n_processed}."
        )

    phasing_mode = config.get("phasing_mode", "auto")

    if phasing_mode not in ("auto", "console", "slider"):
        print(colored(f"Warning: unknown phasing_mode '{phasing_mode}'; using 'auto'.", "yellow"))
        phasing_mode = "auto"

    skip_phasing = state["ppm_missing"] and is_first_folder_of_first_group

    if phasing_mode == "auto":
        spectra, phasing_modes, phase_params = phase_spectra_auto(unphased)

        phasing_records = [
            {
                "mode": phasing_modes[i],
                "p0": phase_params[i]["p0"],
                "p1": phase_params[i]["p1"],
            }
            for i in range(n_exp)
        ]
    else:
        spectra, phasing_records = phase_spectra_interactive(
            unphased, sat_trans_hz, source_type, folder_name_short,
            ppm_axis=ppm_axis, skip=skip_phasing,
            phasing_mode=phasing_mode,
        )

    # Accumulate for the group-level plot
    current_exp_spectra = []
    for exp_idx in range(n_exp):
        current_exp_spectra.append({
            'ppm_axis': ppm_axis,
            'spectrum': spectra[exp_idx],
            'label': f"{exp_idx:>2} : {sat_trans_hz[exp_idx]:.2f}"
        })
    group_spectra_to_plot.append({
        'name': folder_name_short,
        'spectra': current_exp_spectra
    })

    if state["ppm_missing"] and is_first_folder_of_first_group:
        # Show a temporary plot of the first folder so the user
        # can select the ppm range interactively.
        plot_spectra(
            title=f"{label} - Select ppm range",
            spectra_data=group_spectra_to_plot,
            visibility=config.get("plot_visibility", get_default_visibility()),
            window_title=f"{label}: Select ppm range"
        )
        plt.pause(0.05)
        start_ppm, end_ppm = ask_user_for_ppm_range()
        state["start_ppm"] = start_ppm
        state["end_ppm"] = end_ppm
        state["ppm_missing"] = False
        config["start_ppm"] = start_ppm
        config["end_ppm"] = end_ppm
        config["ppm_missing"] = False
        if config_name:
            save_config(config_name, config)

    start_idx = ppm_to_index(uc, state["end_ppm"])
    end_idx = ppm_to_index(uc, state["start_ppm"])

    max_vals, max_indexes, global_max, global_min = find_max_vals(
        spectra, start_idx, end_idx
    )
    max_vals = normalize_max_vals(max_vals, global_max, global_min)

    zero_corrected_ppm = correct_sat_frequencies(
        sat_trans_hz, max_indexes, work_offset_hz, uc, bf1
    )

    combined = list(zip(sat_trans_hz, max_indexes, max_vals, zero_corrected_ppm))
    combined.sort()
    sat_trans_hz[:], max_indexes[:], max_vals[:], zero_corrected_ppm[:] = zip(*combined)

    res = process_zspectrum_and_integrals(max_vals, zero_corrected_ppm)

    experiment_entry = {
        "source_type":  source_type,
        "sat_trans_hz": sat_trans_hz,
        "bf1":          bf1,
        "max_vals":     max_vals,
        "phasing":      phasing_records,
    }
    experiment_entry.update(res)

    plot_z_spectrum(
        x=res["spline_fit_results"]["x"],
        y=res["spline_fit_results"]["y"],
        x_fit=res["spline_fit_results"]["x_fit"],
        y_fit=res["spline_fit_results"]["y_fit"],
        title=f" {label}: {folder_name_short}",
        invert_x=True,
        add_lorentz=True,
        lorentzian_envelope_results=res["lorentzian_envelope_results"],
        add_sigmoid=True,
        sigmoidal_envelope_results=res["sigmoidal_envelope_results"],
        diff_x=res["diff_x"],
        diff_y=res["diff_y"],
        diff_label="Lorentzian envelope - Spline fit",
        visibility=config.get("plot_visibility", get_default_visibility()),
        color=group_color(label=label, all_groups=groups),
        window_title=f" {label}: spline fit for {folder_name_short}"
    )

    return folder_name_short, experiment_entry

# ----------------------------------------------------------------------
# Phasing interattivo (Stage 1: console)
# ----------------------------------------------------------------------
from matplotlib.widgets import Slider, Button

def phase_spectra_interactive(
    unphased, sat_trans_hz, source_type, folder_label,
    ppm_axis=None, skip=False, phasing_mode="console",
):
    if phasing_mode == "slider":
        return phase_spectra_slider(
            unphased, sat_trans_hz, source_type, folder_label,
            ppm_axis=ppm_axis, skip=skip,
        )
    return phase_spectra_console(
        unphased, sat_trans_hz, source_type, folder_label,
        ppm_axis=ppm_axis, skip=skip,
    )

def _phase_setup(unphased, ppm_axis, skip):
    """
    Shared setup for the interactive phasing functions.

    Returns
    -------
    (phased, pivots, pivot_ppm, records, early)
        phased     : auto-phased display spectra (reversed, phased)
        pivots     : {exp_idx: pivot_idx}  (argmax |spec| on the auto result)
        pivot_ppm  : {exp_idx: pivot_ppm or None}
        records    : list of dicts, one per exp_idx, mode = 'auto'|'auto_fallback'
        early      : True if the caller should return immediately
                     without opening any figure (skip=True or n==0)
    """

    phased, auto_modes, phase_params = phase_spectra_auto(unphased)

    n = len(unphased)

    pivots = {
        i: _find_pivot(phased[i])
        for i in range(n)
    }

    pivot_ppm = {
        i: (
            float(ppm_axis[pivots[i]])
            if ppm_axis is not None
            else None
        )
        for i in range(n)
    }

    records = []

    for i in range(n):
        p0_auto = phase_params[i]["p0"]
        p1_auto = phase_params[i]["p1"]

        p0_pivot, p1_display = _auto_phase_to_pivot(
            p0_auto,
            p1_auto,
            pivots[i],
            len(unphased[i])
        )

        records.append({
            "mode": auto_modes[i],
            "p0_auto": p0_auto,
            "p1_auto": p1_auto,
            "p0_pivot": p0_pivot,
            "p1_display": p1_display,
            "pivot_idx": pivots[i],
            "pivot_ppm": pivot_ppm[i],
        })

    early = bool(skip) or n == 0

    return phased, pivots, pivot_ppm, records, early

def _set_nmr_axis_orientation(ax, ppm_axis):
    """Ensure the ppm axis follows the NMR convention."""
    if ppm_axis is not None:
        ax.set_xlim(
            float(np.max(ppm_axis)),
            float(np.min(ppm_axis))
        )

def _auto_phase_to_pivot(p0_auto, p1_auto, pivot_idx, n_points):
    """
    Convert autophase parameters to the reversed-spectrum
    convention, with p0 referenced to the selected pivot.

    Parameters
    ----------
    p0_auto : float
        Zero-order phase returned by nmrglue autops.
    p1_auto : float
        First-order phase returned by nmrglue autops.
    pivot_idx : int
        Pivot index in the reversed spectrum.
    n_points : int
        Number of spectral points.

    Returns
    -------
    tuple[float, float]
        (p0_pivot, p1_display), in degrees.
    """

    p1_display = -p1_auto

    p0_display = (
        p0_auto
        + p1_auto * (n_points - 1) / n_points
    )

    p0_pivot = (
        p0_display
        + p1_display * pivot_idx / n_points
    )

    return float(p0_pivot), float(p1_display)

def phase_spectra_slider(
    unphased, sat_trans_hz, source_type, folder_label,
    ppm_axis=None, skip=False,
):
    phased, pivots, pivot_ppm, records, early = _phase_setup(
        unphased, ppm_axis, skip
    )
    if early:
        return phased, records

    # Last accepted manual phase correction
    last_phase = [None]
    
    # Initial phase parameters from autophase
    initial_p0 = records[0]["p0_pivot"]
    initial_p1 = records[0]["p1_display"]

    # Compute slider limits from all autophase results
    all_p0 = [r["p0_pivot"] for r in records]
    all_p1 = [r["p1_display"] for r in records]

    p0_min = min(-180.0, min(all_p0) - 30.0)
    p0_max = max(180.0, max(all_p0) + 30.0)

    p1_min = min(-720.0, min(all_p1) - 90.0)
    p1_max = max(720.0, max(all_p1) + 90.0)

    n = len(unphased)
    n_points = len(unphased[0])
    state = {"i": 0, "result": None}
    suppress   = [True]    # blocca i callback durante set_val programmatico
    slider_used = [False]  # l'utente ha mosso almeno uno slider?
    
    fig = plt.figure(figsize=(12, 7))

    try:
        mgr = fig.canvas.manager
        if hasattr(mgr, "window"):
            try:
                mgr.window.raise_()          # Qt
            except AttributeError:
                try:
                    mgr.window.lift()        # Tk
                except AttributeError:
                    pass
    except Exception:
        pass

    ax        = fig.add_axes([0.08, 0.34, 0.88, 0.58])
    ax_p0     = fig.add_axes([0.18, 0.24, 0.67, 0.03])
    ax_p1     = fig.add_axes([0.18, 0.19, 0.67, 0.03])
    ax_piv    = fig.add_axes([0.18, 0.14, 0.67, 0.03])
    bx_accept = fig.add_axes([0.15, 0.04, 0.18, 0.05])
    bx_all    = fig.add_axes([0.41, 0.04, 0.20, 0.05])
    bx_skip   = fig.add_axes([0.68, 0.04, 0.18, 0.05])
    s_p0 = Slider(
        ax_p0,
        'p0 (°)',
        p0_min,
        p0_max,
        valinit=initial_p0,
        valfmt='%.2f'
    )

    s_p1 = Slider(
        ax_p1,
        'p1 (°)',
        p1_min,
        p1_max,
        valinit=initial_p1,
        valfmt='%.2f'
    )  
    if ppm_axis is not None:
        ppm_axis = np.asarray(ppm_axis, dtype=float)

        if len(ppm_axis) != n_points:
            raise ValueError(
                "ppm_axis length does not match spectrum length."
            )

        if not np.all(np.isfinite(ppm_axis)):
            raise ValueError(
                "ppm_axis contains non-finite values."
            )

        ppm_steps = np.unique(ppm_axis)

        s_piv = Slider(
            ax_piv,
            'pivot (ppm)',
            float(ppm_steps[0]),
            float(ppm_steps[-1]),
            valinit=float(ppm_axis[pivots[0]]),
            valstep=ppm_steps,
            valfmt='%.2f'
        )

        # Reverse slider orientation to match NMR convention.
        ax_piv.set_xlim(
            float(ppm_steps[-1]),
            float(ppm_steps[0])
        )

    else:
        s_piv = Slider(
            ax_piv,
            'pivot (idx)',
            0,
            n_points - 1,
            valinit=pivots[0],
            valstep=1,
            valfmt='%d'
        )

    b_accept = Button(bx_accept, 'Accept')
    b_all    = Button(bx_all,    'Apply to all')
    b_skip   = Button(bx_skip,   'Skip rest')

    line = [None]
    pivot_line = [None]

    def _current_spec(idx):

        if not slider_used[0]:
            return phased[idx]

        return _apply_phase_pivot(
            unphased[idx][::-1],
            float(s_p0.val),
            float(s_p1.val),
            pivots[idx]
        )

    def _setup_render(idx):
        ax.clear()

        ax.set_xlabel(
            "Chemical shift (ppm)"
            if ppm_axis is not None
            else "Points"
        )

        if ppm_axis is not None:
            _set_nmr_axis_orientation(ax, ppm_axis)
                    
        line[0], = ax.plot([], [], lw=0.9)
        
        pivot_x = (
            float(ppm_axis[pivots[idx]])
            if ppm_axis is not None
            else pivots[idx]
        )

        pivot_line[0] = ax.axvline(
            pivot_x,
            color='red',
            linestyle='--',
            alpha=0.4,
            label='pivot'
        )

        ax.legend(loc='upper right', fontsize=8)
        ax.grid(True, alpha=0.3)
        _update_render(idx)

    def _update_pivot_marker(idx):
        if pivot_line[0] is not None:
            pivot_x = (
                float(ppm_axis[pivots[idx]])
                if ppm_axis is not None
                else pivots[idx]
            )

            pivot_line[0].set_xdata([pivot_x, pivot_x])
            
    def _update_render(idx):
        spec = _current_spec(idx)
        x_axis = (
            ppm_axis
            if ppm_axis is not None
            else np.arange(len(spec))
        )

        line[0].set_data(x_axis, np.real(spec))
        piv_ppm = pivot_ppm[idx]
        piv_txt = f"pivot {piv_ppm:.2f} ppm" if piv_ppm is not None else "pivot n/a"
        label = (f"[{source_type}] {folder_label} — spettro {idx+1}/{n} "
                f"(sat_trans = {sat_trans_hz[idx]:.2f} Hz)\n")
        
        if slider_used[0]:
            label += (f"manual p0={s_p0.val:+.1f}° p1={s_p1.val:+.1f}° "
                    f"— {piv_txt}")
        else:
            label += f"auto ({records[idx]['mode']}) — {piv_txt}"

        ax.set_title(label)
        ax.relim(); 
        ax.autoscale_view()
        fig.canvas.draw_idle()

    def _on_pivot(val):

        if suppress[0]:
            return

        i = state["i"]

        old_pivot = pivots[i]

        if ppm_axis is not None:
            new_pivot = int(np.argmin(np.abs(ppm_axis - val)))
        else:
            new_pivot = int(round(val))

        if new_pivot == old_pivot:
            return

        npts = len(unphased[i])

        new_p0 = (
            float(s_p0.val)
            + float(s_p1.val) * (new_pivot - old_pivot) / npts
        )

        pivots[i] = new_pivot

        pivot_ppm[i] = (
            float(ppm_axis[new_pivot])
            if ppm_axis is not None
            else None
        )

        suppress[0] = True
        try:
            s_p0.set_val(new_p0)
        finally:
            suppress[0] = False

        _update_pivot_marker(i)
        _update_render(i)
        
    def _on_slider(_):
        if suppress[0]:
            return
        slider_used[0] = True
        _update_render(state["i"])

    s_p0.on_changed(_on_slider)
    s_p1.on_changed(_on_slider)
    s_piv.on_changed(_on_pivot)

    def _enter(idx):
        """
        Initialize sliders for the current spectrum.

        Use the previous accepted manual correction when available.
        Otherwise, use the current spectrum's autophase parameters.
        """

        suppress[0] = True

        try:
            if last_phase[0] is not None:

                previous = last_phase[0]

                # Restore the previous pivot position in ppm.
                if ppm_axis is not None and previous["pivot_ppm"] is not None:
                    pivots[idx] = int(
                        np.argmin(
                            np.abs(ppm_axis - previous["pivot_ppm"])
                        )
                    )

                p1 = previous["p1"]

                # Convert absolute p0 to the current pivot convention.
                p0 = (
                    previous["p0_absolute"]
                    + p1 * pivots[idx] / len(unphased[idx])
                )

                # Apply the inherited phase correction.
                slider_used[0] = True

            else:

                # Use autophase parameters.
                p0 = records[idx]["p0_pivot"]
                p1 = records[idx]["p1_display"]

                slider_used[0] = False

            if p0 < s_p0.valmin:
                s_p0.valmin = p0 - 30.0

            if p0 > s_p0.valmax:
                s_p0.valmax = p0 + 30.0

            s_p0.ax.set_xlim(s_p0.valmin, s_p0.valmax)

            s_p0.set_val(p0)
            s_p1.set_val(p1)

            pivot_value = (
                float(ppm_axis[pivots[idx]])
                if ppm_axis is not None
                else pivots[idx]
            )

            s_piv.set_val(pivot_value)

            pivot_ppm[idx] = (
                float(ppm_axis[pivots[idx]])
                if ppm_axis is not None
                else None
            )

        finally:
            suppress[0] = False

        _setup_render(idx)
        
    def _accept(_):
        state["result"] = "accept"

    def _all(_):
        state["result"] = "all"
    
    def _skip(_):
        state["result"] = "skip"

    b_accept.on_clicked(_accept)
    b_all.on_clicked(_all)
    b_skip.on_clicked(_skip)
    fig.canvas.mpl_connect('key_press_event', lambda e: (
        _accept(None) if e.key in ('enter', 'return') else
        _all(None)    if e.key == 'a' else
        _skip(None)   if e.key == 's' else None
    ))

    def _commit(j, p0, p1, pivot_idx=None):
        """
        Apply and store the accepted manual phase correction.
        """

        piv = pivot_idx if pivot_idx is not None else pivots[j]

        ppm = (
            float(ppm_axis[piv])
            if ppm_axis is not None
            else None
        )

        phased[j] = _apply_phase_pivot(
            unphased[j][::-1],
            p0,
            p1,
            piv
        )

        records[j].update({
            "mode": "manual",
            "p0": float(p0),
            "p1": float(p1),
            "pivot_idx": piv,
            "pivot_ppm": ppm,
        })

    def _save_last_phase(idx):
        """
        Store the current phase correction for subsequent spectra.
        """

        p0 = float(s_p0.val)
        p1 = float(s_p1.val)

        pivot_idx = pivots[idx]
        npts = len(unphased[idx])

        last_phase[0] = {
            "p0_absolute": (
                p0 - p1 * pivot_idx / npts
            ),
            "p1": p1,
            "pivot_ppm": (
                float(ppm_axis[pivot_idx])
                if ppm_axis is not None
                else None
            ),
        }

    try:
        for i in range(n):

            state["i"] = i
            state["result"] = None

            # Initialize current spectrum.
            _enter(i)

            # Wait for user interaction.
            while state["result"] is None:

                if not plt.fignum_exists(fig.number):
                    state["result"] = "closed"
                    break

                fig.canvas.start_event_loop(0.05)

            action = state["result"]

            manual = slider_used[0]

            p0_now = float(s_p0.val) if manual else None
            p1_now = float(s_p1.val) if manual else None

            # --------------------------------------------------
            # Window closed
            # --------------------------------------------------
            if action == "closed":

                if manual:
                    _commit(i, p0_now, p1_now)

                break

            # --------------------------------------------------
            # Accept current spectrum
            # --------------------------------------------------
            if action == "accept":

                if manual:

                    # Apply the current phase correction.
                    _commit(i, p0_now, p1_now)

                    # Save it for the next spectrum.
                    _save_last_phase(i)

                continue

            # --------------------------------------------------
            # Skip remaining spectra
            # --------------------------------------------------
            if action == "skip":

                if manual:
                    _commit(i, p0_now, p1_now)

                return phased, records

            # --------------------------------------------------
            # Apply current correction to all remaining spectra
            # --------------------------------------------------
            if action == "all":

                if not manual:
                    return phased, records

                p0_absolute = (
                    p0_now
                    - p1_now * pivots[i] / len(unphased[i])
                )

                for j in range(i, n):
                    pivot_j = pivots[j]

                    p0_j = (
                        p0_absolute
                        + p1_now * pivot_j / len(unphased[j])
                    )

                    _commit(
                        j,
                        p0_j,
                        p1_now,
                        pivot_idx=pivot_j
                    )

                return phased, records

    finally:
        plt.close(fig)

    return phased, records

def phase_spectra_console(
    unphased: Dict[int, np.ndarray],
    sat_trans_hz: list,
    source_type: str,
    folder_label: str,
    ppm_axis=None,
    skip: bool = False,
    prompt_cap: int = 200,
) -> Tuple[Dict[int, np.ndarray], List[dict]]:
    """
    Console-driven interactive per-spectrum phasing.

    The user is shown each spectrum in turn (reversed, i.e. display
    orientation) and may accept it, re-enter p0/p1 to rephase, skip the
    rest of the folder, or accept all remaining spectra.

    Parameters
    ----------
    unphased : Dict[int, np.ndarray]
        Output of prepare_spectra (un-reversed, un-phased).
    sat_trans_hz : list
        Saturation frequencies, for display only.
    source_type : str
        'pv' or 'ts', for display only.
    folder_label : str
        Short folder name, for display only.
    skip : bool
        If True, skip interactive review (used when ppm selection is
        pending on the very first folder of the first group) and return
        auto-phased spectra with mode 'auto'/'auto_fallback'.
    prompt_cap : int
        Safety bound on the number of prompts.

    Returns
    -------
    (phased_display_spectra, phasing_records)
        phasing_records is a LIST indexed by exp_idx, to survive JSON
        round-trip without int->str key coercion:
            [{"mode": "auto"|"auto_fallback"|"manual",
              "p0": float (only if manual),
              "p1": float (only if manual)}, ...]

    Notes
    -----
    p0 and p1 are applied on the ALREADY-REVERSED spectrum, so their
    visual sign matches the displayed axis.
    """
    phased, auto_modes, phase_params = phase_spectra_auto(unphased)
    n = len(unphased)
    
    pivot_idx = {i: _find_pivot(phased[i]) for i in range(n)}
    pivot_ppm = {
        i: (float(ppm_axis[pivot_idx[i]]) if ppm_axis is not None else None)
        for i in range(n)
    }

    phasing_records = [
        {
            "mode": auto_modes[i],
            "p0": phase_params[i]["p0"],
            "p1": phase_params[i]["p1"],
        }
        for i in range(n)
    ]

    last_user_p0: Optional[float] = None
    last_user_p1: Optional[float] = None

    fig = plt.figure()
    ax = fig.add_subplot(111)

    def _current_spec(i):
        if last_user_p0 is None:
            return phased[i]                          # auto
        return _apply_phase_pivot(
            unphased[i][::-1], last_user_p0, last_user_p1, pivot_idx[i]
        )

    def _describe(i):
        if last_user_p0 is None:
            return f"mode: auto ({phasing_records[i]['mode']})"
        return f"p0={last_user_p0:+.1f}° p1={last_user_p1:+.1f}°"

    def _render_spec(idx, spec, extra_label=""):
        ax.clear()
        x_axis = ppm_axis if ppm_axis is not None else np.arange(len(spec))
        ax.plot(x_axis, np.real(spec))
        ax.set_xlabel("Chemical shift (ppm)" if ppm_axis is not None else "Points")
        if ppm_axis is not None:
            ax.invert_xaxis()

        pivot_label = "pivot"
        if pivot_ppm[idx] is not None:
            pivot_label += f" @ {pivot_ppm[idx]:.2f} ppm"
        pivot_x = (
            ppm_axis[pivot_idx[idx]]
            if ppm_axis is not None
            else pivot_idx[idx]
        )

        ax.axvline(
            pivot_x,
            color="red",
            linestyle="--",
            alpha=0.4,
            label=pivot_label
        )
        ax.set_title(
            f"[{source_type}] {folder_label} — spettro {idx+1}/{n} "
            f"(sat_trans = {sat_trans_hz[idx]:.2f} Hz) {extra_label}"
        )
        ax.legend(loc="upper right", fontsize=8)
        ax.grid(True, alpha=0.3)
        fig.canvas.draw_idle()
        plt.pause(0.01)
        
    try:
        for i in range(n):
            while True:
                spec = _current_spec(i)
                _render_spec(i, spec, _describe(i))

                print(
                    f"\n[{source_type}] {folder_label} — "
                    f"spettro {i+1}/{n} "
                    f"(sat_trans = {sat_trans_hz[i]:.2f} Hz) — "
                    f"{_describe(i)}"
                )
                choice = input(
                    "  [Enter=accetta e passa al prossimo, "
                    "p=rephase, a=applica a tutti i restanti, "
                    "s=salta il resto in auto]: "
                ).strip().lower()

                if choice == "":
                    # Accetta questo spettro con i valori correnti
                    if last_user_p0 is not None:
                        phased[i] = spec
                        phasing_records[i] = {
                            "mode":      "manual",
                            "p0":        last_user_p0,
                            "p1":        last_user_p1,
                            "pivot_idx": pivot_idx[i],
                            "pivot_ppm": pivot_ppm[i],
                        }
                    # se last_user è None, phased[i] resta auto
                    break

                if choice == "p":
                    try:
                        p0 = float(input("  p0 (gradi, fase AL PIVOT): ").strip())
                        p1 = float(input("  p1 (gradi, pendenza): ").strip())
                    except ValueError:
                        print(colored("  Valori non validi.", "red"))
                        continue
                    last_user_p0, last_user_p1 = p0, p1
                    continue

                if choice == "a":
                    # Accetta questo + applica a tutti i restanti senza prompt
                    for j in range(i, n):
                        if last_user_p0 is None:
                            # Nulla da applicare: auto-phase i restanti
                            continue
                        phased[j] = _apply_phase_pivot(
                            unphased[j][::-1], last_user_p0, last_user_p1,
                            pivot_idx[j],
                        )
                        phasing_records[j] = {
                            "mode":      "manual",
                            "p0":        last_user_p0,
                            "p1":        last_user_p1,
                            "pivot_idx": pivot_idx[j],
                            "pivot_ppm": pivot_ppm[j],
                        }
                    return phased, phasing_records

                if choice == "s":
                    # Accetta questo, salta il resto in auto
                    if last_user_p0 is not None:
                        phased[i] = spec
                        phasing_records[i] = {
                            "mode":      "manual",
                            "p0":        last_user_p0,
                            "p1":        last_user_p1,
                            "pivot_idx": pivot_idx[i],
                            "pivot_ppm": pivot_ppm[i],
                        }
                    print(colored(
                        "  Resto del folder in auto-phase.", "yellow"
                    ))
                    return phased, phasing_records

                print(colored("  Scelta non riconosciuta.", "red"))
    finally:
        plt.close(fig)

    return phased, phasing_records

# ----------------------------------------------------------------------
# Pipeline per un singolo z-spectrum
# ----------------------------------------------------------------------
def process_zspectrum_and_integrals(max_vals, zero_corrected_ppm) -> Dict[str, Any]:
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
# Statistiche di gruppo e p-value
# ----------------------------------------------------------------------
def _compute_group_stats(experiments: Dict[str, Any]) -> Dict[str, Any]:
    """Statistiche (mean/std) degli integrali su tutti gli esperimenti di un gruppo."""
    integrals_list = [
        exp["integrals"]
        for exp in experiments.values()
        if exp.get("integrals")
    ]
    if not integrals_list:
        return {"mean": {}, "std": {}}
    regions = list(integrals_list[0].keys())
    mean_dict, std_dict = {}, {}
    for reg in regions:
        vals = [d[reg] for d in integrals_list if reg in d]
        n = len(vals)
        if n > 1:
            mean_dict[reg] = float(np.mean(vals))
            std_dict[reg] = float(np.std(vals, ddof=1))
        elif n == 1:
            mean_dict[reg] = float(vals[0])
            std_dict[reg] = 0.0
        else:
            mean_dict[reg] = 0.0
            std_dict[reg] = 0.0
    return {"integrals_mean": mean_dict, "integrals_std": std_dict}

def _compute_pvalues(
    ref_experiments: Dict[str, Any],
    sample_experiments: Dict[str, Any],
    test: str = 't-test',
) -> Dict[str, Optional[float]]:
    ref_integrals = [
        exp["integrals"] for exp in ref_experiments.values() if exp.get("integrals")
    ]
    sample_integrals = [
        exp["integrals"] for exp in sample_experiments.values() if exp.get("integrals")
    ]
    if not ref_integrals or not sample_integrals:
        print("Not enough data for p-value calculation.")
        return {}
    regions = list(ref_integrals[0].keys())
    pvalues = {}
    for reg in regions:
        ref_vals = [d[reg] for d in ref_integrals if reg in d]
        samp_vals = [d[reg] for d in sample_integrals if reg in d]
        if len(ref_vals) < 2 or len(samp_vals) < 2:
            pvalues[reg] = None
            continue
        if test == 't-test':
            _, p = stats.ttest_ind(ref_vals, samp_vals, equal_var=False)
        elif test == 'mann-whitney':
            _, p = stats.mannwhitneyu(ref_vals, samp_vals, alternative='two-sided')
        else:
            raise ValueError(f"Unknown test: {test}")
        pvalues[reg] = float(p)
    return pvalues

# ----------------------------------------------------------------------
# Differenze replicate e griglia comune
# ----------------------------------------------------------------------
def build_common_ppm_grid(
    experiments: Dict[str, Any],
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
    experiments: Dict[str, Any],
    x_fit_ppm: Optional[np.ndarray] = None,
    n_points: int = N_POINTS_FIT,
    compute_integrals: bool = True,
) -> Dict[str, Any]:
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
    for key, entry in experiments.items():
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

# ----------------------------------------------------------------------
# Elaborazione spettri (da FID a spettro phased)
# ----------------------------------------------------------------------
def _apply_phase_pivot(spec_reversed, p0_pivot, p1_pivot, pivot_idx):
    """Apply p0/p1 with the pivot at pivot_idx (reversed/display array)."""
    n = len(spec_reversed)
    p0_ps = p0_pivot - p1_pivot * pivot_idx / n
    return apply_phase(spec_reversed, p0_ps, p1_pivot)

def _find_pivot(spec_reversed):
    """Index of the most intense peak in a reversed/display spectrum."""
    return int(np.argmax(np.abs(spec_reversed)))

def apply_phase(data: np.ndarray, p0: float, p1: float) -> np.ndarray:
    """
    Apply zero-order and first-order phase correction to a complex spectrum.

    Parameters
    ----------
    data : np.ndarray
        Complex spectrum.
    p0 : float
        Zero-order phase (degrees).
    p1 : float
        First-order phase (degrees).

    Returns
    -------
    np.ndarray
        Phase-corrected spectrum (complex).
    """
    return ng.proc_base.ps(data, p0=p0, p1=p1)

def show_phase(data: np.ndarray, p0: float, p1: float) -> None:
    """
    Display a plot of the real part of the spectrum after phase correction.

    Parameters
    ----------
    data : np.ndarray
        Complex spectrum.
    p0 : float
        Zero-order phase (degrees).
    p1 : float
        First-order phase (degrees).
    """
    phased = apply_phase(data, p0, p1)
    plt.plot(np.real(phased))
    plt.show()

