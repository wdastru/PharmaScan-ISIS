import numpy as np
import nmrglue as ng
from typing import List, Optional, Tuple, Dict
import matplotlib.pyplot as plt
from matplotlib.widgets import Slider, Button
from termcolor import colored

# Low-level phase helpers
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

def _apply_phase_pivot(spec_reversed, p0_pivot, p1_pivot, pivot_idx):
    """Apply p0/p1 with the pivot at pivot_idx (reversed/display array)."""
    n = len(spec_reversed)
    p0_ps = p0_pivot - p1_pivot * pivot_idx / n
    return apply_phase(spec_reversed, p0_ps, p1_pivot)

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

def _find_pivot(spec_reversed):
    """Index of the most intense peak in a reversed/display spectrum."""
    return int(np.argmax(np.abs(spec_reversed)))

# Automatic phasing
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

# Interactive phasing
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

def _set_nmr_axis_orientation(ax, ppm_axis):
    """Ensure the ppm axis follows the NMR convention."""
    if ppm_axis is not None:
        ax.set_xlim(
            float(np.max(ppm_axis)),
            float(np.min(ppm_axis))
        )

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
