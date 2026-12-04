# ----------------------------------------------------------------------
# Correzione frequenze di saturazione
# ----------------------------------------------------------------------
import numpy as np
from termcolor import colored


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
    
    if min_positive_idx is None or min_negative_idx is None:
        raise ValueError(
            f"Cannot compute zero-delta correction: need at least one "
            f"positive and one negative saturation frequency besides the "
            f"on-resonance point at idx {zero_idx}. "
            f"Got positive_idx={min_positive_idx}, "
            f"negative_idx={min_negative_idx}, "
            f"sat_trans_hz={list(sat_trans_hz)}."
        )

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
