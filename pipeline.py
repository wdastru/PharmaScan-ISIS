"""
processing.py
Elaborazione dei dati: ricerca massimi, correzione frequenze,
integrali, pipeline z-spectrum, statistiche di gruppo.
"""
import numpy as np
import matplotlib.pyplot as plt
from termcolor import colored

from constants import get_default_visibility
from config import save_config
from data_io import _read_bruker_parameters, load_spectra, rebuild_unit_conversion
from plotting import plot_spectra, plot_z_spectrum, group_color
from utils import ask_user_for_ppm_range
from phasing import phase_spectra_auto, phase_spectra_interactive
from spectral_processing import (
    prepare_spectra, 
    ppm_to_index, 
    find_max_vals, 
    normalize_max_vals
)
from zspectrum import process_zspectrum_and_integrals
from frequency_correction import correct_sat_frequencies

def process_bruker_folder(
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

def process_text_file(
    entry,
    bf1,
    groups,
    config,
    label,
    existing_keys
):
    """
    Process one text-file saturation-transfer experiment.

    Parameters
    ----------
    entry
        Path to the text file.

    bf1 : float
        Observation frequency in MHz.

    label : str
        Experimental group label.

    groups
        Complete group configuration, used for plot styling.

    config
        Analysis configuration.

    existing_keys
        Experiment keys already present in the current group.

    Returns
    -------
    tuple[str, dict]
        Experiment key and processed experiment data.
    """

    # Generate a unique experiment key.
    base_name = entry.stem
    key = base_name
    counter = 1
    existing_keys = set(existing_keys)

    while key in existing_keys:
        key = f"{base_name}_{counter}"
        counter += 1

    data = np.loadtxt(
        entry, 
        comments="#"
    )
    
    if data.ndim != 2 or data.shape[1] < 2:
        raise ValueError(
            "File must contain at least two columns."
        )
    
    sat_trans_hz = data[:, 0].tolist()
    max_vals     = data[:, 1].tolist()
    max_vals = normalize_max_vals(
        max_vals, 
        max(max_vals), 
        min(max_vals),
    )

    #try:
    #    bf1_file = config["groups"][grp_idx]["BF1"][file_idx]
    #except (KeyError, TypeError, IndexError) as e:
    #    print(colored(
    #        f"Missing/invalid BF1 for {entry}: {e}",
    #        "red", attrs=["bold"],
    #    ))
    #    continue

    # NOTA: Si assume che i dati nei file di testo siano 
    # già stati corretti (zero-delta, allineamento) dall'utente 
    # prima dell'importazione. È sufficiente convertire 
    # le frequenze in ppm dividendo per BF1.
    zero_corrected_ppm = [
        st / bf1 
        for st in sat_trans_hz
    ]
        
    #except Exception as e:
    #    print(colored(
    #        f"Error reading file {entry}: {e}",
    #        "red", attrs=["bold"],
    #    ))
    #    continue

    combined = list(zip(
        zero_corrected_ppm, 
        max_vals, 
        sat_trans_hz
    ))
    combined.sort()
    (
        zero_corrected_ppm,
        max_vals,
        sat_trans_hz,
    ) = map(list, zip(*combined))

    res = process_zspectrum_and_integrals(
        max_vals, 
        zero_corrected_ppm
    )

    experiment_entry  = {
        "source_type":  "text",
        "sat_trans_hz": sat_trans_hz,
        "bf1":          bf1,
        "max_vals":     max_vals,
    }
    experiment_entry.update(res)

    plot_z_spectrum(
        x=res["spline_fit_results"]["x"],
        y=res["spline_fit_results"]["y"],
        x_fit=res["spline_fit_results"]["x_fit"],
        y_fit=res["spline_fit_results"]["y_fit"],
        title=f"{label}: {key}",
        invert_x=True,
        add_lorentz=True,
        lorentzian_envelope_results=res["lorentzian_envelope_results"],
        add_sigmoid=True,
        sigmoidal_envelope_results=res["sigmoidal_envelope_results"],
        diff_x=res["diff_x"],
        diff_y=res["diff_y"],
        diff_label="Lorentzian envelope - Spline fit",
        visibility=config.get(
            "plot_visibility", 
            get_default_visibility()
        ),
        color=group_color(
            label=label, 
            all_groups=groups
        ),
        window_title=f"{label}: spline fit for file {key}"
    )

    return key, experiment_entry