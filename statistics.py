"""
Statistical analysis of experimental groups.

Functions for computing group-level summary statistics and
statistical comparisons between reference and sample groups.
"""
import numpy as np
from typing import Dict, Any, Optional
from scipy import stats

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
