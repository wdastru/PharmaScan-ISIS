"""
reader_ng.py

Processing of Bruker NMR data for saturation transfer experiments.
Reads FIDs, applies corrections, displays spectra with interactive checkboxes,
allows the user to select a ppm range, and calculates maxima to generate
a saturation transfer curve.

Supports multiple groups (reference + any number of sample groups).
"""

import copy
from statistics import _compute_group_stats, _compute_pvalues
from typing import Any

import matplotlib.pyplot as plt
import nmrglue as ng
import numpy as np
from termcolor import colored

from cache import load_cache, save_cache
from config import (
    METABOLITE_REGIONS,
    _resolve_group_source,
    ensure_complete_config,
    select_or_create_config,
)
from constants import BRUKER_SOURCE_TYPES, CACHE_DIR, get_default_visibility
from export import save_analysis_results
from pipeline import process_bruker_folder, process_text_file
from plotting import (
    group_color,
    plot_all_z_spectra,
    plot_group_breakdown,
    plot_group_difference,
    plot_groups_comparison,
    plot_spectra,
    plot_z_spectrum,
)
from theme import apply_theme
from utils import ask_yes_no, get_git_hash
from zspectrum import collect_replicate_differences

print(f"Using nmrglue version: {ng.__version__}")

CACHE_DIR.mkdir(exist_ok=True)

# ----------------------------------------------------------------------
# Core analysis routine
# ----------------------------------------------------------------------
def run_analysis(config_name: str, config: dict[str, Any]) -> None:
    METABOLITE_REGIONS.clear()
    METABOLITE_REGIONS.update(copy.deepcopy(config["metabolite_regions"]))
    plt.ion()

    groups = config["groups"]
    state = {
        "ppm_missing": config.get("ppm_missing", False),
        "start_ppm":   config.get("start_ppm"),
        "end_ppm":     config.get("end_ppm"),
    }

    # Struttura di lavoro annidata: gruppo -> esperimenti + summary + p_values
    groups_data: dict[str, dict[str, Any]] = {
        grp["label"]: {
            "is_reference": grp.get("is_reference", False),
            "experiments":  {},
            "summary":      None,
            "p_values":     None,
        }
        for grp in groups
    }
    # Metadati per-gruppo (solo per i controlli di consistenza di work_offset_hz)
    group_meta: dict[str, dict[str, Any]] = {grp["label"]: {} for grp in groups}

    # Contenitore finale, assemblato alla fine del ramo live
    analysis_results: dict = {}

    # ------------------------------------------------------------------
    # Cache
    # ------------------------------------------------------------------
    cached = load_cache(config_name, config)
    use_cache = False
    if cached:
        use_cache = ask_yes_no(
            f"Cache valida trovata per '{config_name}'. Vuoi evitare il ricalcolo?",
            default=True,
        )

    if cached and use_cache:
        analysis_results = cached
        cached_groups = analysis_results.get("groups", {})

        # 1. Group-difference plots
        for label, gd in cached_groups.items():
            if gd.get("summary"):
                plot_group_difference(
                    group_label=label,
                    group_data=gd["summary"],
                    visibility=config.get("plot_visibility", get_default_visibility()),
                    window_title=f"Group {label} – Averaged Difference (da cache)",
                    color=group_color(label=label, all_groups=groups)
                )

        # 2. Z-spectra per esperimento
        for label, gd in cached_groups.items():
            for key, res in gd.get("experiments", {}).items():
                if res.get("spline_fit_results", {}).get("fit_successful"):
                    plot_z_spectrum(
                        x=res["zero_corrected_ppm"],
                        y=res["sigmoid_corrected"],
                        x_fit=res["fit_x"],
                        y_fit=res["spline_fit_results"]["y_fit"],
                        title=f"Spline: {key}",
                        invert_x=True,
                        add_lorentz=True,
                        lorentzian_envelope_results=res.get("lorentzian_envelope_results"),
                        add_sigmoid=True,
                        sigmoidal_envelope_results=res.get("sigmoidal_envelope_results"),
                        diff_x=res["fit_x"],
                        diff_y=res["diff_y"],
                        diff_label="Lorentzian envelope - Spline fit",
                        visibility=config.get("plot_visibility", get_default_visibility()),
                        color=group_color(label=label, all_groups=groups),
                        window_title=f"Spline fit: {key} (da cache)"
                    )

        # 3. Recupera group_stats (top-level)
        group_stats = analysis_results.get("group_stats", {})

        # 4. Barre per gruppo
        for label, gd in cached_groups.items():
            if not gd.get("experiments"):
                continue
            per_folder = {}
            for exp in gd["experiments"].values():
                for region, val in exp.get("integrals", {}).items():
                    per_folder.setdefault(region, []).append(val)
            plot_group_breakdown(
                group_label=label,
                group_stats=group_stats,
                per_folder_integrals={label: per_folder},
                folder_names=list(gd["experiments"].keys()),
                visibility=config.get("plot_visibility", get_default_visibility()),
                title=f"{label} group breakdown (da cache)",
                window_title=f"{label} group breakdown (da cache)",
            )

        # 5. Grafico multi-gruppo con p-values
        p_values_for_plot = {
            lbl: gd["p_values"]
            for lbl, gd in cached_groups.items()
            if not gd["is_reference"] and gd.get("p_values")
        }
        plot_groups_comparison(
            group_stats, p_values_for_plot, groups,
            visibility=config.get("plot_visibility", get_default_visibility()),
            title="Groups comparison (da cache)",
            window_title="Groups comparison (da cache)",
        )

        # ------------------------------------------------------------
        # 6. Tutti gli Z-spectra raggruppati (da cache)
        # ------------------------------------------------------------
        title_zs = "All groups - Averaged Difference (da cache)"
        plot_all_z_spectra(
            groups=groups,
            analysis_results=analysis_results,
            visibility=config.get("plot_visibility", get_default_visibility()),
            title=title_zs,
            window_title=title_zs,
        )

        # --- Saving ---
        save_analysis_results(analysis_results=analysis_results, config_name=config_name)
        print("Press Enter to exit...")
        input()
        plt.close("all")
        return

    # ------------------------------------------------------------------
    # Live analysis
    # ------------------------------------------------------------------
    for grp_idx, grp in enumerate(groups):
        label = grp["label"]
        source_type, entries = _resolve_group_source(grp)
        experiments = groups_data[label]["experiments"]

        # ---------- Bruker branch ----------
        if source_type in BRUKER_SOURCE_TYPES:   # {"pv", "ts"}

            group_spectra_to_plot = []
            for entry in entries:
                key, exp_entry = process_bruker_folder(
                    entry,
                    source_type=source_type,
                    label=label,
                    config=config,
                    config_name=config_name,
                    group_meta=group_meta,
                    experiments=experiments,
                    groups=groups,
                    state=state,
                    group_spectra_to_plot=group_spectra_to_plot,
                    is_first_folder_of_first_group=(
                        grp_idx == 0 and entry is entries[0]
                    ),
                )
                experiments[key] = exp_entry

            # After all folders of this Bruker group, plot all spectra together
            if group_spectra_to_plot:
                plot_spectra(
                    title=f"{label} - All Spectra",
                    spectra_data=group_spectra_to_plot,
                    visibility=config.get("plot_visibility", get_default_visibility()),
                    window_title=f"{label}: All Spectra",
                )

        else:   # source_type == "text": txt data files (sat_trans_hz vs max_vals)
            bf1_values = grp.get("BF1", [])

            for file_idx, entry in enumerate(entries):

                try:
                    bf1 = bf1_values[file_idx]

                except (TypeError, IndexError):
                    print(colored(
                        f"Missing/invalid BF1 for {entry}",
                        "red",
                        attrs=["bold"],
                    ))
                    continue

                try:
                    key, exp_entry = process_text_file(
                        entry=entry,
                        bf1=bf1,
                        label=label,
                        groups=groups,
                        config=config,
                        existing_keys=experiments.keys(),
                    )

                except Exception as e:  # noqa: BLE001
                    # Intentional broad catch: a failed experiment must not
                    # interrupt the processing of the remaining files.
                    print(
                        colored(
                            f"Error processing file {entry}: "
                            f"{type(e).__name__}: {e}",
                            "red",
                            attrs=["bold"],
                        )
                    )
                    continue
                
                experiments[key] = exp_entry

        # ---------- Summary del gruppo ----------
        if experiments:
            val_arr = np.array([e["max_vals"]     for e in experiments.values()])
            sat_arr = np.array([e["sat_trans_hz"] for e in experiments.values()])
            n = len(experiments)
            mean_max_vals = np.mean(val_arr, axis=0).tolist()
            mean_sat      = np.mean(sat_arr, axis=0).tolist()
            y_raw_sd = (
                np.std(val_arr, axis=0, ddof=1).tolist() if n > 1
                else [0] * len(val_arr[0])
            )

            coll_res = collect_replicate_differences(experiments, compute_integrals=True)
            fit_x = coll_res["fit_x"]
            first_bf1 = next(iter(experiments.values())).get("bf1")

            groups_data[label]["summary"] = {
                "y_raw_mean":    mean_max_vals,
                "x_raw_mean_hz": mean_sat,
                "y_raw_sd":      y_raw_sd,
                "spline_fit_results": {
                    "x_fit": fit_x,
                    "y_fit": coll_res["y_spline_mean"],
                    "fit_label": "Spline fit (mean of replicates, corrected)",
                    "fit_successful": True,
                },
                "lorentzian_envelope_results": {
                    "x": fit_x,
                    "y": coll_res["y_lorentzian_mean"],
                    "fit_label": "Lorentzian envelope (mean of replicates)",
                    "fit_successful": True,
                },
                "x_data":                    coll_res["x_data"],
                "y_corrected_at_data_mean":  coll_res["y_corrected_at_data_mean"],
                "y_corrected_at_data_sem":   coll_res["y_corrected_at_data_sem"],
                "bf1":       first_bf1,
                "fit_x":     fit_x,
                "y_diff_mean": coll_res["y_diff_mean"],
                "y_diff_sem":  coll_res["y_diff_sem"],
                "integrals_of_mean_curve": coll_res["integrals_of_mean_curve"],
            }

            plot_group_difference(
                group_label=label,
                group_data=groups_data[label]["summary"],
                visibility=config.get("plot_visibility", get_default_visibility()),
                window_title=f"Group {label} - Averaged Difference",
                color=group_color(label=label, all_groups=groups)
            )

    # ------------------------------------------------------------------
    # Statistiche finale
    # ------------------------------------------------------------------
    group_stats = {
        label: _compute_group_stats(gd["experiments"])
        for label, gd in groups_data.items()
        if gd["experiments"]
    }

    ref_label = next(
        (lbl for lbl, gd in groups_data.items() if gd["is_reference"]),
        None,
    )
    if ref_label:
        ref_experiments = groups_data[ref_label]["experiments"]
        for label, gd in groups_data.items():
            if label == ref_label or not gd["experiments"]:
                continue
            gd["p_values"] = _compute_pvalues(
                ref_experiments, gd["experiments"], test="t-test"
            )

    # ------------------------------------------------------------------
    # Assemblaggio finale + plot di riepilogo + save
    # ------------------------------------------------------------------
    analysis_results["groups"] = groups_data
    analysis_results["group_stats"] = group_stats
    analysis_results["__script_version__"] = get_git_hash(short=True)

    p_values_for_plot = {
        lbl: gd["p_values"]
        for lbl, gd in groups_data.items()
        if not gd["is_reference"] and gd.get("p_values")
    }
    plot_groups_comparison(
        group_stats, p_values_for_plot, groups,
        visibility=config.get("plot_visibility", get_default_visibility()),
        title="Groups comparison (ricalcolati)",
        window_title="Groups comparison (ricalcolati)",
    )

    for label, gd in groups_data.items():
        if not gd["experiments"]:
            continue
        per_folder = {}
        for exp in gd["experiments"].values():
            for region, val in exp.get("integrals", {}).items():
                per_folder.setdefault(region, []).append(val)
        plot_group_breakdown(
            group_label=label,
            group_stats=group_stats,
            per_folder_integrals={label: per_folder},
            folder_names=list(gd["experiments"].keys()),
            visibility=config.get("plot_visibility", get_default_visibility()),
            title=f"{label} group breakdown (ricalcolati)",
            window_title=f"{label} group breakdown (ricalcolati)",
        )

    # --- Saving ---
    # ---- Tutti gli Z-spectra raggruppati (ricalcolati) ----
    title_zs = "All groups - Averaged Difference (ricalcolati)"
    plot_all_z_spectra(
        groups=groups,
        analysis_results=analysis_results,
        visibility=config.get("plot_visibility", get_default_visibility()),
        title=title_zs,
        window_title=title_zs,
    )
    analysis_results["__script_version__"] = get_git_hash(short=True)
    save_cache(config_name, config, analysis_results)
    save_analysis_results(analysis_results=analysis_results, config_name=config_name)

    print("Press Enter to exit...")
    input()
    plt.close("all")

# ----------------------------------------------------------------------
# Entry point
# ----------------------------------------------------------------------
def main() -> None:
    # Apply the global matplotlib theme BEFORE any plotting.
    # This affects every figure created afterwards (both the live branch
    # and the cache branch), because it sets plt.rcParams.
    apply_theme()

    config_name, config_data = select_or_create_config()
    complete_config = ensure_complete_config(config_name, config_data)
    run_analysis(config_name, complete_config)

if __name__ == "__main__":
    main()
