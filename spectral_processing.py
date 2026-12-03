import numpy as np
import nmrglue as ng
from typing import Optional, Dict, List, Tuple, Any
from termcolor import colored

from phasing import phase_spectra_auto

# ----------------------------------------------------------------------
# Ricerca massimi e normalizzazione
# ----------------------------------------------------------------------
def next_power_of_2(n):
    if n < 1:
        return 1
    return 1 << (n - 1).bit_length()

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
    lb = lb_Hz / dic.copy().get("acqus", {}).get("SW_h", 1.0)
    unphased: Dict[int, np.ndarray] = {}
    for exp_idx in range(n_exp):
        fid = data[exp_idx, :]
        fid = ng.bruker.remove_digital_filter(dic, data=fid)
        fid_zf = ng.proc_base.zf_size(fid, size=next_power_of_2(len(fid)))
        fid_apod = ng.proc_base.em(fid_zf, lb)
        unphased[exp_idx] = ng.proc_base.fft(fid_apod)
    return unphased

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
