# test_reader_ng.py
import matplotlib
import matplotlib.pyplot as plt
import nmrglue as ng
import numpy as np
import pytest

matplotlib.use("Agg")
from statistics import _compute_group_stats

from matplotlib.backend_bases import FigureCanvasBase
from scipy.integrate import simpson
from scipy.interpolate import PchipInterpolator

import phasing
from config import _enforce_pure_group_sources, _resolve_group_source
from constants import N_POINTS_FIT, get_default_metabolite_regions
from data_io import parameter_extract, rebuild_unit_conversion
from fitting import (
    _gamma_upper_bound,
    constrained_lorentzian,
    constrained_sigmoid,
    estimate_constrained_lorentzian,
    estimate_constrained_sigmoid,
    spline_fit,
)
from frequency_correction import replace_zero_delta
from phasing import _apply_phase_pivot, _auto_phase_to_pivot, _set_nmr_axis_orientation
from spectral_processing import find_maximum, ppm_to_index, prepare_spectra
from zspectrum import (
    build_common_ppm_grid,
    collect_replicate_differences,
    compute_regions_integrals,
)


# ----------------------------------------------------------------------
# Tests for find_maximum
# ----------------------------------------------------------------------
class TestFindMaximum:
    def test_full_array(self):
        arr = np.array([1, 3, 2, 5, 4])
        val, idx = find_maximum(arr)
        assert val == 5
        assert idx == 3

    def test_with_limits(self):
        arr = np.array([1, 3, 5, 2, 4])
        val, idx = find_maximum(arr, start=1, end=4)  # indices 1,2,3 → values 3,5,2
        assert val == 5
        assert idx == 2

# ----------------------------------------------------------------------
# Tests for compute_regions_integrals
# ----------------------------------------------------------------------
class TestComputeRegionsIntegrals:
    def test_constant_y(self):
        """With y=1, integral = region width."""
        x_fit = np.linspace(-10, 10, N_POINTS_FIT)
        y_fit = np.ones_like(x_fit)
        integrals = compute_regions_integrals(x_fit, y_fit)
        for region, spec in get_default_metabolite_regions().items():
            start, end = spec["ppm"]
            expected = end - start
            assert np.isclose(integrals[region], expected, rtol=1e-6, atol=1e-9), \
                f"Region {region}: expected {expected}, got {integrals[region]} "

    @pytest.mark.parametrize("region", list(get_default_metabolite_regions().keys()))
    def test_triangle(self, region):
        """Triangle peaking at 1 → integral = width/2."""
        start, end = get_default_metabolite_regions()[region]["ppm"]
        x_fit = np.linspace(start, end, N_POINTS_FIT)
        centre = (start + end) / 2
        width = end - start
        y_fit = 1.0 - np.abs(x_fit - centre) / (width / 2)

        integrals = compute_regions_integrals(x_fit, y_fit)
        expected = width / 2
        assert np.isclose(integrals[region], expected, rtol=1e-4, atol=1e-7), \
            f"Region {region}: expected {expected}, got {integrals[region]}"

    def test_oscillatory(self):
        """Compare with high‑resolution Simpson reference."""
        def oscillatory(x):
            return 0.5 + 0.3 * np.sin(2 * np.pi * x / 5) + 0.2 * np.cos(2 * np.pi * x / 2.5)

        # Dense reference grid
        x_full = np.linspace(-10, 10, 2000)
        y_full = oscillatory(x_full)
        reference = {}
        for region, spec in get_default_metabolite_regions().items():
            start, end = spec["ppm"]
            mask = (x_full >= start) & (x_full <= end)
            if np.any(mask):
                x_reg = x_full[mask]
                y_reg = y_full[mask]
                ref = simpson(y_reg, x_reg) if len(x_reg) > 3 else np.trapezoid(y_reg, x_reg)
            else:
                ref = 0.0
            reference[region] = ref

        # Coarse grid used by the actual function
        x_fit = np.linspace(-10, 10, N_POINTS_FIT)
        y_fit = oscillatory(x_fit)
        computed = compute_regions_integrals(x_fit, y_fit)

        for region in get_default_metabolite_regions():
            assert np.isclose(computed[region], reference[region], rtol=1e-2, atol=1e-5), \
                f"Region {region}: reference {reference[region]:.6f}, got {computed[region]:.6f}"

# ----------------------------------------------------------------------
# Tests for parameter_extract
# ----------------------------------------------------------------------
# Minimal method‑file snippets
SAT_TRANS_FL_BLOCK = (
    "##$PVM_SatTransFL= ( 19 )\n"
    "-1094.20948068296 1094.20948068296 -972.630649495964 972.630649495964\n"
    "-851.051818308968 851.051818308968 -729.472987121973 729.472987121973\n"
    "-607.894155934977 607.894155934977 -486.315324747982 486.315324747982\n"
    "-364.736493560986 364.736493560986 -243.157662373991 243.157662373991\n"
    "-121.578831186995 121.578831186995 0\n"
    "##$PVM_SatTransRepetitions=19\n"
    "##$PVM_SatTransRefScan=Off\n"
)

WORK_OFFSET_BLOCK = (
    "##$PVM_FrqWorkOffset= ( 8 )\n"
    "-252.155018851338 0 0 0 0 0 0 0\n"
    "##$PVM_FrqWork= ( 8 )\n"
    "121.578831186995 0 0 0 0 0 0 0\n"
)

EXPECTED_SAT_TRANS_FL = [
    -1094.20948068296, 1094.20948068296, -972.630649495964, 972.630649495964,
    -851.051818308968, 851.051818308968, -729.472987121973, 729.472987121973,
    -607.894155934977, 607.894155934977, -486.315324747982, 486.315324747982,
    -364.736493560986, 364.736493560986, -243.157662373991, 243.157662373991,
    -121.578831186995, 121.578831186995, 0.0
]

EXPECTED_WORK_OFFSET = [-252.155018851338, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]

class TestParameterExtract:
    def test_sat_trans_fl(self, tmp_path):
        file = tmp_path / "method"
        file.write_text(SAT_TRANS_FL_BLOCK)
        result = parameter_extract(file, "PVM_SatTransFL")
        assert result == EXPECTED_SAT_TRANS_FL

    def test_work_offset(self, tmp_path):
        file = tmp_path / "method"
        file.write_text(WORK_OFFSET_BLOCK)
        result = parameter_extract(file, "PVM_FrqWorkOffset")
        assert result == EXPECTED_WORK_OFFSET

    def test_missing_header(self, tmp_path):
        file = tmp_path / "method"
        file.write_text("##$SomeOther= ( 2 )\n1.0 2.0\n")
        with pytest.raises(ValueError, match="non trovato"):
            parameter_extract(file, "PVM_SatTransFL")

    def test_too_many_numbers(self, tmp_path, capsys):
        block = (
            "##$PVM_SatTransFL= ( 2 )\n"
            "10.0 20.0 30.0\n"
            "##$NextParam= ( 1 )\n"
            "100.0\n"
        )
        file = tmp_path / "method"
        file.write_text(block)
        result = parameter_extract(file, "PVM_SatTransFL")
        assert result == [10.0, 20.0]
        captured = capsys.readouterr().out
        assert "Attenzione" in captured

# ----------------------------------------------------------------------
# Tests for statistical accumulation helpers
# ----------------------------------------------------------------------
class TestStatistics:
    def test_compute_integrals_stats(self):
        experiments = {
            "s1": {"integrals": {"regionA": 1.0, "regionB": 2.0}},
            "s2": {"integrals": {"regionA": 2.0, "regionB": 4.0}},
            "s3": {"integrals": {"regionA": 3.0, "regionB": 6.0}},
        }
        stats = _compute_group_stats(experiments)
        mean, std = stats["integrals_mean"], stats["integrals_std"]

        assert np.isclose(mean["regionA"], 2.0)
        assert np.isclose(mean["regionB"], 4.0)
        assert np.isclose(std["regionA"], 1.0)   # sample std of 1,2,3
        assert np.isclose(std["regionB"], 2.0)   # sample std of 2,4,6

        # Single sample → std = 0
        single = _compute_group_stats({"s1": experiments["s1"]})
        assert single["integrals_mean"]["regionA"] == 1.0
        assert single["integrals_std"]["regionA"] == 0.0

# ----------------------------------------------------------------------
# Tests for Spline fit
# ----------------------------------------------------------------------
class TestSplineFit:
    def test_spline_passes_through_original_points(self):
        x = np.array([1, 2, 3, 4])
        y = np.array([2, 4, 1, 3])
        # Build an x_fit that includes the original x values
        x_fit = np.linspace(1, 4, 50)
        res = spline_fit(x, y, x_fit=x_fit)
        assert res["fit_successful"]
        # Find indices of original x in x_fit
        idx = [np.argmin(np.abs(x_fit - xi)) for xi in x]
        np.testing.assert_allclose(res["y_fit"][idx], y, rtol=1e-3)

    def test_x_fit_custom(self):
        x = np.array([0, 1, 2])
        y = np.array([0, 1, 0])
        custom_x = np.linspace(0, 2, 10)
        res = spline_fit(x, y, x_fit=custom_x)
        assert np.array_equal(res["x_fit"], custom_x)

    def test_spline_fit_returns_valid_output(self):
        x = np.array([1.0, 2.0, 3.0, 4.0])
        y = np.array([2.0, 4.0, 1.0, 3.0])
        res = spline_fit(x, y, n_points=50)

        assert res["fit_successful"] is True
        assert isinstance(res["x"], np.ndarray)
        assert isinstance(res["y"], np.ndarray)
        assert isinstance(res["x_fit"], np.ndarray)
        assert isinstance(res["y_fit"], np.ndarray)
        assert res["x_fit"].shape == (50,)
        assert res["y_fit"].shape == (50,)
        np.testing.assert_array_equal(res["x"], x)
        np.testing.assert_array_equal(res["y"], y)

class TestBuildCommonPpmGrid:
    def test_basic(self):
        """Two replicates with overlapping ppm ranges."""
        experiments = {
            "rep1": {"zero_corrected_ppm": [-2.0, 1.0, 5.0]},
            "rep2": {"zero_corrected_ppm": [0.0, 3.0, 6.0]},
        }

        x = build_common_ppm_grid(experiments, n_points=5)

        assert x.min() == 0.0
        assert x.max() == 5.0
        assert len(x) == 5
        assert np.allclose(x, np.linspace(0.0, 5.0, 5))
        
    def test_no_overlap(self):
        """Raise ValueError when experiments have no overlapping ppm range."""
        experiments = {
            "rep1": {"zero_corrected_ppm": [-5.0, -3.0, -1.0]},
            "rep2": {"zero_corrected_ppm": [1.0, 3.0, 5.0]},
        }

        with pytest.raises(
            ValueError,
            match="Experiments do not share a valid ppm interval"
        ):
            build_common_ppm_grid(experiments, n_points=5)

    def test_identical_ranges(self):
        """Replicates with identical ranges should preserve the full range."""
        experiments = {
            "rep1": {"zero_corrected_ppm": [-5.0, 0.0, 5.0]},
            "rep2": {"zero_corrected_ppm": [-5.0, 2.0, 5.0]},
        }

        x = build_common_ppm_grid(experiments, n_points=5)

        assert np.allclose(x, np.linspace(-5.0, 5.0, 5))
        
    def test_single_replicate(self):
        """Only one replicate: range = its own min/max."""
        experiments = {
            "only": {"zero_corrected_ppm": [10.0, 20.0]}
        }
        x = build_common_ppm_grid(experiments, n_points=3)
        assert x.min() == 10.0
        assert x.max() == 20.0
        assert len(x) == 3
        assert np.allclose(x, np.linspace(10.0, 20.0, 3))

    def test_multiple_replicates_different_lengths(self):
        """Different number of points per replicate."""
        experiments = {
            "a": {"zero_corrected_ppm": [1.0, 4.0]},
            "b": {"zero_corrected_ppm": [2.0, 3.0, 5.0]},
        }

        x = build_common_ppm_grid(experiments, n_points=10)

        assert x.min() == 2.0
        assert x.max() == 4.0
        assert len(x) == 10
        assert np.allclose(x, np.linspace(2.0, 4.0, 10))

    def test_missing_zero_corrected_ppm(self):
        """Missing 'zero_corrected_ppm' raises ValueError."""
        experiments = {
            "bad": {"max_vals": [0.5]}  # no zero_corrected_ppm
        }
        with pytest.raises(ValueError, match="Missing 'zero_corrected_ppm'"):
            build_common_ppm_grid(experiments)

    def test_empty_ppm_list(self):
        """Empty list raises ValueError."""
        experiments = {
            "rep": {"zero_corrected_ppm": []}
        }
        with pytest.raises(ValueError, match="empty"):
            build_common_ppm_grid(experiments)

    def test_invalid_range(self):
        """Raise ValueError when the common ppm range has zero width."""
        experiments = {
            "a": {"zero_corrected_ppm": [5.0, 5.0]}
        }

        with pytest.raises(
            ValueError,
            match="Experiments do not share a valid ppm interval"
        ):
            build_common_ppm_grid(experiments)

class TestCollectReplicateDifferences:
    def test_two_replicates_same(self):
        """Two identical replicates -> y_diff_sem = 0 and diff = lor - spline."""
        x_data = np.array([0.0, 1.0, 2.0])
        sigmoid_corrected = np.array([0.8, 1.0, 0.9])
        A, gamma, y_min = 1.2, 1.0, 0.5
        experiments = {
            "rep1": {"zero_corrected_ppm": x_data.tolist(),
                     "sigmoid_corrected": sigmoid_corrected.tolist(),
                     "A": A, "gamma": gamma, "y_min": y_min},
            "rep2": {"zero_corrected_ppm": x_data.tolist(),
                     "sigmoid_corrected": sigmoid_corrected.tolist(),
                     "A": A, "gamma": gamma, "y_min": y_min},
        }
        x_common = np.linspace(0.0, 2.0, 20)
        result = collect_replicate_differences(
            experiments, x_fit_ppm=x_common, compute_integrals=False
        )
        assert np.allclose(result["y_diff_sem"], 0.0)
        assert result["y_diff_mean"].shape == (20,)
        # y_diff_mean = y_lorentzian_mean - y_spline_mean
        np.testing.assert_allclose(
            result["y_diff_mean"],
            result["y_lorentzian_mean"] - result["y_spline_mean"],
            rtol=1e-12, atol=1e-15,
        )

    def test_single_replicate(self):
        """Single replicate: SEM = 0, mean = its diff."""
        x_data = np.array([0.0, 2.0])
        sigmoid_corrected = np.array([0.6, 0.8])
        A, gamma, y_min = 1.0, 0.5, 0.4
        experiments = {
            "rep": {"zero_corrected_ppm": x_data.tolist(),
                    "sigmoid_corrected": sigmoid_corrected.tolist(),
                    "A": A, "gamma": gamma, "y_min": y_min}
        }
        x_common = np.linspace(0.0, 2.0, 5)
        result = collect_replicate_differences(
            experiments, x_fit_ppm=x_common, compute_integrals=False
        )
        assert np.allclose(result["y_diff_sem"], 0.0)
        assert result["y_diff_mean"].shape == (5,)

    def test_integrals_computation(self):
        """integrals_of_mean_curve should be a dict."""
        x_data = np.array([0.0, 1.0])
        sigmoid_corrected = np.array([0.5, 0.5])
        A, gamma, y_min = 1.0, 10.0, 0.5   # Lorentzian nearly flat
        experiments = {
            "rep": {"zero_corrected_ppm": x_data.tolist(),
                    "sigmoid_corrected": sigmoid_corrected.tolist(),
                    "A": A, "gamma": gamma, "y_min": y_min}
        }
        x_common = np.linspace(0.0, 1.0, 100)
        result = collect_replicate_differences(
            experiments, x_fit_ppm=x_common, compute_integrals=True
        )
        assert "integrals_of_mean_curve" in result
        assert isinstance(result["integrals_of_mean_curve"], dict)

    def test_integrals_consistency(self):
        """Integral of mean difference == mean of per-replicate integrals (same grid)."""
        x_common = np.linspace(-5, 5, 100)

        entry1 = {
            "zero_corrected_ppm": np.array([-3.0, 0.0, 4.0]),
            "sigmoid_corrected": np.array([0.6, 0.9, 0.7]),
            "A": 1.2, "gamma": 2.0, "y_min": 0.5,
        }
        entry2 = {
            "zero_corrected_ppm": np.array([-4.0, -1.0, 2.0, 5.0]),
            "sigmoid_corrected": np.array([0.5, 0.8, 1.0, 0.6]),
            "A": 1.3, "gamma": 1.5, "y_min": 0.4,
        }

        experiments = {"r1": entry1, "r2": entry2}

        # Manual: per-replicate diff curves, then mean of their integrals
        per_replicate_integrals = []
        for e in experiments.values():
            ppm = np.asarray(e["zero_corrected_ppm"])
            sig = np.asarray(e["sigmoid_corrected"])
            y_lor = constrained_lorentzian(x_common, e["A"], e["gamma"], e["y_min"])
            y_spline = PchipInterpolator(ppm, sig)(x_common)
            per_replicate_integrals.append(
                compute_regions_integrals(x_common, y_lor - y_spline)
            )

        regions = list(per_replicate_integrals[0].keys())
        mean_integrals_manual = {
            reg: float(np.mean([p[reg] for p in per_replicate_integrals]))
            for reg in regions
        }

        result = collect_replicate_differences(
            experiments, x_fit_ppm=x_common, compute_integrals=True
        )

        for reg in regions:
            assert np.isclose(
                result["integrals_of_mean_curve"][reg],
                mean_integrals_manual[reg],
                rtol=1e-10, atol=1e-15,
            ), f"Region {reg}: expected {mean_integrals_manual[reg]}, " \
               f"got {result['integrals_of_mean_curve'][reg]}"
class TestEnforcePureGroupSources:
    # ---------- no-op cases ----------

    def test_pure_folders_untouched(self):
        groups = [{"label": "g", "folders": ["/a"], "topspin_folders": [], "files": []}]
        assert _enforce_pure_group_sources(groups) is False
        assert groups[0]["folders"] == ["/a"]
        assert groups[0]["topspin_folders"] == []
        assert groups[0]["files"] == []

    def test_pure_topspin_untouched(self):
        groups = [{"label": "g", "folders": [], "topspin_folders": ["/b"], "files": []}]
        assert _enforce_pure_group_sources(groups) is False
        assert groups[0]["topspin_folders"] == ["/b"]

    def test_pure_files_untouched(self):
        groups = [{"label": "g", "folders": [], "topspin_folders": [], "files": ["/c"]}]
        assert _enforce_pure_group_sources(groups) is False
        assert groups[0]["files"] == ["/c"]

    def test_empty_group_untouched(self):
        groups = [{"label": "g", "folders": [], "topspin_folders": [], "files": []}]
        assert _enforce_pure_group_sources(groups) is False

    def test_empty_group_list(self):
        assert _enforce_pure_group_sources([]) is False

    def test_group_without_source_keys(self):
        # Minimal dict: only "label". No folders/topspin_folders/files at all.
        groups = [{"label": "g"}]
        assert _enforce_pure_group_sources(groups) is False

    # ---------- enforcement cases ----------

    def test_folders_beat_files(self, capsys):
        groups = [{"label": "g", "folders": ["/a"], "files": ["/c"], "BF1": [51.7]}]
        assert _enforce_pure_group_sources(groups) is True
        assert groups[0]["folders"] == ["/a"]
        assert groups[0]["files"] == []
        assert groups[0]["BF1"] == []

        out = capsys.readouterr().out
        assert "Warning" in out
        assert "multiple data sources" in out
        assert "folders, files" in out
        assert "Keeping 'folders'" in out
        assert "clearing files" in out

    def test_folders_beat_topspin(self):
        groups = [{"label": "g", "folders": ["/a"], "topspin_folders": ["/b"]}]
        assert _enforce_pure_group_sources(groups) is True
        assert groups[0]["folders"] == ["/a"]
        assert groups[0]["topspin_folders"] == []

    def test_topspin_beat_files(self):
        groups = [{
            "label": "g",
            "folders": [],
            "topspin_folders": ["/b"],
            "files": ["/c"],
            "BF1": [51.7],
        }]
        assert _enforce_pure_group_sources(groups) is True
        assert groups[0]["topspin_folders"] == ["/b"]
        assert groups[0]["files"] == []
        # BF1 is cleared: surviving source is not "files"
        assert groups[0]["BF1"] == []

    def test_all_three_populated(self, capsys):
        groups = [{
            "label": "g",
            "folders": ["/a"],
            "topspin_folders": ["/b"],
            "files": ["/c"],
            "BF1": [51.7],
        }]
        assert _enforce_pure_group_sources(groups) is True
        assert groups[0]["folders"] == ["/a"]
        assert groups[0]["topspin_folders"] == []
        assert groups[0]["files"] == []
        assert groups[0]["BF1"] == []

        out = capsys.readouterr().out
        assert "folders, topspin_folders, files" in out

    def test_bf1_preserved_when_files_wins(self):
        # files cannot win by priority when another source is present, so this
        # documents the *absence* of the case: BF1 stays only when nothing
        # was dropped. Actually, "files" is last in priority, so this case
        # cannot occur through this function. Kept as a documented no-op.
        groups = [{"label": "g", "files": ["/c"], "BF1": [51.7]}]
        assert _enforce_pure_group_sources(groups) is False
        assert groups[0]["BF1"] == [51.7]

    # ---------- multi-group behaviour ----------

    def test_multiple_groups_independent(self):
        groups = [
            {"label": "mixed", "folders": ["/a"], "files": ["/c"], "BF1": [51.7]},
            {"label": "pure",  "folders": ["/b"], "topspin_folders": [], "files": []},
        ]
        assert _enforce_pure_group_sources(groups) is True
        # mixed cleaned
        assert groups[0]["files"] == []
        assert groups[0]["BF1"] == []
        # pure untouched
        assert groups[1]["folders"] == ["/b"]

    def test_two_mixed_groups_both_cleaned(self):
        groups = [
            {"label": "a", "folders": ["/1"], "files": ["/2"], "BF1": [51.7]},
            {"label": "b", "topspin_folders": ["/3"], "files": ["/4"], "BF1": [51.7]},
        ]
        assert _enforce_pure_group_sources(groups) is True
        assert groups[0]["folders"] == ["/1"] and groups[0]["files"] == []
        assert groups[1]["topspin_folders"] == ["/3"] and groups[1]["files"] == []

    def test_no_groups_modified_returns_false_even_if_empty_sources(self):
        # A group with empty lists everywhere is *not* "mixed".
        groups = [
            {"label": "a", "folders": [], "topspin_folders": [], "files": []},
            {"label": "b", "folders": ["/x"]},
        ]
        assert _enforce_pure_group_sources(groups) is False                

class TestResolveGroupSource:
    def test_pv(self):
        grp = {"label": "g", "folders": ["/a"], "topspin_folders": [], "files": []}
        assert _resolve_group_source(grp) == ("pv", ["/a"])

    def test_ts(self):
        grp = {"label": "g", "folders": [], "topspin_folders": ["/b"], "files": []}
        assert _resolve_group_source(grp) == ("ts", ["/b"])

    def test_text(self):
        grp = {"label": "g", "folders": [], "topspin_folders": [], "files": ["/c"]}
        assert _resolve_group_source(grp) == ("text", ["/c"])

    def test_empty_raises(self):
        grp = {"label": "g", "folders": [], "topspin_folders": [], "files": []}
        with pytest.raises(ValueError, match="no data source"):
            _resolve_group_source(grp)

    def test_missing_keys_raises(self):
        # Only "label" present: no source keys at all
        grp = {"label": "g"}
        with pytest.raises(ValueError, match="no data source"):
            _resolve_group_source(grp)

    def test_unnamed_group_raises_with_placeholder(self):
        with pytest.raises(ValueError, match="<unnamed>"):
            _resolve_group_source({})

    def test_mixed_priority_pv(self):
        # Should not happen after enforcement, but the helper is still
        # well-defined on mixed input and documented by its priority order.
        grp = {"label": "g", "folders": ["/a"], "topspin_folders": ["/b"], "files": ["/c"]}
        assert _resolve_group_source(grp) == ("pv", ["/a"])

    def test_mixed_priority_ts(self):
        grp = {"label": "g", "folders": [], "topspin_folders": ["/b"], "files": ["/c"]}
        assert _resolve_group_source(grp) == ("ts", ["/b"])        

class TestReplaceZeroDelta:
    def test_exact_zero(self):
        sat   = [-100.0, -50.0, 0.0, 50.0, 100.0]
        delta = [   1.0,   2.0, 99.0,  4.0,   5.0]
        result = replace_zero_delta(sat, delta)
        # mean of neighbour deltas: (delta[3] + delta[1]) / 2 = (4 + 2) / 2 = 3
        # zero position gets 3, then all shifted by -3:
        #   [1-3, 2-3, 3-3, 4-3, 5-3] = [-2, -1, 0, 1, 2]
        assert result == [-2.0, -1.0, 0.0, 1.0, 2.0]
        
    def test_almost_zero(self):
        sat = [-100.0, -50.0, 1e-15, 50.0, 100.0]
        delta = [1.0, 2.0, 99.0, 4.0, 5.0]
        result = replace_zero_delta(sat, delta)
        # Same as exact_zero: 1e-15 is treated as 0
        assert result == [-2.0, -1.0, 0.0, 1.0, 2.0]

    def test_near_zero_warns(self, capsys):
        sat = [-100.0, -50.0, 0.5, 50.0, 100.0]
        delta = [1.0, 2.0, 99.0, 4.0, 5.0]
        replace_zero_delta(sat, delta)
        out = capsys.readouterr().out
        assert "Warning" in out
        assert "no saturation frequency near 0 Hz" in out

    def test_symmetric_case_centers_zero_point(self):
        """
        Classic symmetric saturation offsets: the delta at the
        on-resonance point becomes the mean of its two nearest
        neighbours, then every delta is shifted so that point is 0.
        """
        sat = [-2.0, -1.0, 0.0, 1.0, 2.0]
        delta = [10.0, 20.0, 30.0, 40.0, 50.0]

        result = replace_zero_delta(sat, delta)

        # mean of delta at idx 1 (val=-1) and idx 3 (val=+1) = (20+40)/2 = 30
        # shift everything by -30
        assert result == pytest.approx([-20.0, -10.0, 0.0, 10.0, 20.0])

    def test_symmetric_case_zero_point_is_exactly_zero(self):
        """The on-resonance delta must end up exactly 0 after the shift."""
        sat = [-1.0, 0.0, 1.0]
        delta = [5.0, 99.0, 7.0]

        result = replace_zero_delta(sat, delta)

        assert result[1] == pytest.approx(0.0)

    def test_only_positive_raises(self):
        """No negative saturation frequency -> explicit ValueError."""
        sat = [0.0, 1.0, 2.0, 3.0]
        delta = [0.1, 0.2, 0.3, 0.4]

        with pytest.raises(ValueError, match="negative_idx=None"):
            replace_zero_delta(sat, delta)

    def test_only_negative_raises(self):
        """No positive saturation frequency -> explicit ValueError."""
        sat = [-3.0, -2.0, -1.0, 0.0]
        delta = [0.1, 0.2, 0.3, 0.4]

        with pytest.raises(ValueError, match="positive_idx=None"):
            replace_zero_delta(sat, delta)

    def test_single_point_raises(self):
        """A single on-resonance point has no neighbours at all."""
        with pytest.raises(ValueError):
            replace_zero_delta([0.0], [0.1])

    def test_length_mismatch_raises(self):
        with pytest.raises(ValueError, match="same length"):
            replace_zero_delta([-1.0, 0.0, 1.0], [0.1, 0.2])

    def test_near_zero_is_used_as_zero_point(self):
        """
        A value very close to 0 (but not exactly 0) must still be picked
        as the on-resonance reference, and the correction must complete.
        """
        sat = [1e-15, -1.0, 1.0]
        delta = [100.0, 10.0, 20.0]

        result = replace_zero_delta(sat, delta)

        # zero_idx = 0 (closest to 0). mean = (10 + 20)/2 = 15.
        # shift by -15: [85.0, -5.0, 5.0] but the zero point is idx 0.
        assert result[0] == pytest.approx(0.0)
        assert result == pytest.approx([0.0, -5.0, 5.0])

    def test_original_lists_are_not_mutated(self):
        """replace_zero_delta must not modify the input lists in place."""
        sat = [-1.0, 0.0, 1.0]
        delta = [1.0, 2.0, 3.0]
        delta_copy = list(delta)

        replace_zero_delta(sat, delta)

        assert delta == delta_copy

class TestNMRAxisOrientation:
    """Tests for correct NMR ppm axis orientation."""

    @pytest.mark.parametrize("n_updates", [1, 2, 5, 10, 50])
    def test_nmr_axis_orientation_remains_inverted(self, n_updates):
        """Repeated updates must preserve the NMR ppm axis orientation."""

        ppm_axis = np.linspace(10.0, -10.0, 100)

        fig, ax = plt.subplots()

        try:
            for _ in range(n_updates):
                _set_nmr_axis_orientation(ax, ppm_axis)

                left, right = ax.get_xlim()

                assert left > right
                assert np.isclose(left, 10.0)
                assert np.isclose(right, -10.0)

        finally:
            plt.close(fig)    

    @pytest.mark.parametrize(
        "ppm_axis",
        [
            np.linspace(10.0, -10.0, 100),
            np.linspace(-10.0, 10.0, 100),
        ]
    )
    def test_nmr_axis_orientation_independent_of_data_order(self, ppm_axis):
        """NMR axis orientation must not depend on ppm array ordering."""

        fig, ax = plt.subplots()

        try:
            _set_nmr_axis_orientation(ax, ppm_axis)

            left, right = ax.get_xlim()

            assert left > right
            assert np.isclose(left, 10.0)
            assert np.isclose(right, -10.0)

        finally:
            plt.close(fig)     

class TestAutoPhaseConversion:

    @pytest.mark.parametrize(
        "p0_auto,p1_auto,pivot_idx",
        [
            (45.0, 120.0, 100),
            (-90.0, -240.0, 250),
            (0.0, 0.0, 512),
            (175.0, 360.0, 800),
        ]
    )
    def test_auto_phase_reconstruction(
        self, p0_auto, p1_auto, pivot_idx
    ):
        """Converted parameters must reproduce the auto-phased spectrum."""

        rng = np.random.default_rng(42)

        spectrum = (
            rng.normal(size=1024)
            + 1j * rng.normal(size=1024)
        )

        expected = ng.proc_base.ps(
            spectrum,
            p0=p0_auto,
            p1=p1_auto
        )[::-1]

        p0_pivot, p1_display = _auto_phase_to_pivot(
            p0_auto,
            p1_auto,
            pivot_idx,
            len(spectrum)
        )

        actual = _apply_phase_pivot(
            spectrum[::-1],
            p0_pivot,
            p1_display,
            pivot_idx
        )

        np.testing.assert_allclose(
            actual,
            expected,
            rtol=1e-12,
            atol=1e-12
        )       

@pytest.fixture
def bruker_dic():
    """Minimal Bruker-like dictionary for unit-conversion tests."""
    return {
        "acqus": {
            "SW_h": 10000.0,
            "SFO1": 400.0,
            "O1": 0.0,
            "TD": 1024,
        }
    }


@pytest.fixture
def bruker_data():
    """Synthetic Bruker-like dataset: experiments x FID points."""
    n_exp = 3
    n_points = 1000

    return np.zeros(
        (n_exp, n_points),
        dtype=np.complex128,
    )

@pytest.fixture
def bruker_conversion_data(monkeypatch):
    """Synthetic Bruker metadata for unit-conversion tests."""

    n_exp = 3
    n_original = 1000

    bruker_dic = {}

    bruker_data = np.zeros(
        (n_exp, n_original),
        dtype=np.complex128,
    )

    fake_udic = {
        "ndim": 2,
        0: {
            "size": n_exp,
            "complex": False,
            "sw": 1.0,
            "obs": 1.0,
            "car": 0.0,
            "label": "experiment",
            "encoding": "direct",
            "time": False,
            "freq": False,
        },
        1: {
            "size": n_original,
            "complex": True,
            "sw": 10000.0,
            "obs": 400.0,
            "car": 0.0,
            "label": "31P",
            "encoding": "direct",
            "time": True,
            "freq": False,
        },
    }

    monkeypatch.setattr(
        ng.bruker,
        "guess_udic",
        lambda dic, data: fake_udic,
    )

    return bruker_dic, bruker_data

class TestProcessedPPMAxis:
    """Tests for ppm-axis consistency after spectral zero-filling."""

    def test_rebuild_unit_conversion_matches_processed_size(self):
        original_uc = ng.fileio.fileiobase.unit_conversion(
            size=16000,
            cplx=True,
            sw=10000.0,
            obs=400.0,
            car=0.0,
        )

        n_processed = 16384

        uc, ppm_axis = rebuild_unit_conversion(
            original_uc,
            n_processed,
        )

        assert len(ppm_axis) == n_processed
        assert len(uc.ppm_scale()) == n_processed
        assert np.all(np.isfinite(ppm_axis))

    def test_processed_spectrum_and_ppm_axis_have_same_length(
        self,
        monkeypatch,
        bruker_conversion_data,
    ):
        bruker_dic, bruker_data = bruker_conversion_data
        n_exp = bruker_data.shape[0]

        # Digital-filter removal is not under test here.
        monkeypatch.setattr(
            ng.bruker,
            "remove_digital_filter",
            lambda dic, data: data,
        )

        unphased = prepare_spectra(
            bruker_data,
            bruker_dic,
            n_exp,
        )

        n_original = bruker_data.shape[-1]
        n_processed = len(unphased[0])

        # Synthetic unit conversion for the original spectrum.
        original_uc = ng.fileio.fileiobase.unit_conversion(
            size=n_original,
            cplx=True,
            sw=10000.0,
            obs=400.0,
            car=0.0,
        )

        uc, ppm_axis = rebuild_unit_conversion(
            original_uc,
            n_processed,
        )

        assert n_processed > 0
        assert uc._size == n_processed
        assert len(ppm_axis) == n_processed
        assert len(uc.ppm_scale()) == n_processed

        assert all(
            len(spectrum) == n_processed
            for spectrum in unphased.values()
        )

    def test_ppm_index_is_valid_after_zero_filling(self):
        """ppm-to-index conversion must remain valid after zero-filling."""

        n_original = 1000
        n_processed = 1024

        # Unit conversion corresponding to the original spectrum.
        original_uc = ng.fileio.fileiobase.unit_conversion(
            size=n_original,
            cplx=True,
            sw=10000.0,
            obs=400.0,
            car=0.0,
        )

        # Rebuild the conversion for the zero-filled spectrum.
        uc, ppm_axis = rebuild_unit_conversion(
            original_uc,
            n_processed,
        )

        center_ppm = float(np.mean(ppm_axis))

        idx = ppm_to_index(
            uc,
            center_ppm,
        )

        assert len(ppm_axis) == n_processed
        assert uc._size == n_processed
        assert 0 <= idx < n_processed

        ppm_resolution = abs(
            ppm_axis[1] - ppm_axis[0]
        )

        assert np.isclose(
            ppm_axis[idx],
            center_ppm,
            atol=ppm_resolution,
        )

    def test_zero_filling_changes_size_but_preserves_axis_consistency(
        self,
        monkeypatch,
        bruker_dic,
        bruker_data,
    ):
        """Zero-filling must preserve ppm-axis/spectrum size consistency."""

        n_exp = bruker_data.shape[0]

        # Digital-filter removal is outside the scope of this test.
        monkeypatch.setattr(
            ng.bruker,
            "remove_digital_filter",
            lambda dic, data: data,
        )

        unphased = prepare_spectra(
            bruker_data,
            bruker_dic,
            n_exp,
        )

        original_size = bruker_data.shape[-1]
        processed_size = len(unphased[0])

        # Zero-filled size must be at least the original size.
        assert processed_size >= original_size

        # Processed size must be a power of two.
        assert processed_size > 0
        assert processed_size & (processed_size - 1) == 0

        # Build a synthetic unit conversion matching the original
        # spectral dimension.
        original_uc = ng.fileio.fileiobase.unit_conversion(
            size=original_size,
            cplx=True,
            sw=10000.0,
            obs=400.0,
            car=0.0,
        )

        # Rebuild it using the zero-filled size.
        uc, ppm_axis = rebuild_unit_conversion(
            original_uc,
            processed_size,
        )

        assert uc._size == processed_size
        assert len(ppm_axis) == processed_size

        assert all(
            len(spectrum) == len(ppm_axis)
            for spectrum in unphased.values()
        )

@pytest.fixture
def phasing_data(monkeypatch):

    rng = np.random.default_rng(42)

    n_spectra = 3
    n_points = 128

    unphased = {
        i: (
            rng.normal(size=n_points)
            + 1j * rng.normal(size=n_points)
        )
        for i in range(n_spectra)
    }

    ppm_axis = np.linspace(10.0, -10.0, n_points)

    pivots = {i: 40 for i in range(n_spectra)}

    pivot_ppm = {
        i: float(ppm_axis[pivots[i]])
        for i in range(n_spectra)
    }

    phased = {
        i: unphased[i][::-1].copy()
        for i in range(n_spectra)
    }

    records = [
        {
            "mode": "auto",
            "p0_auto": 0.0,
            "p1_auto": 0.0,
            "p0_pivot": 0.0,
            "p1_display": 0.0,
            "pivot_idx": pivots[i],
            "pivot_ppm": pivot_ppm[i],
        }
        for i in range(n_spectra)
    ]

    def fake_phase_setup(unphased_arg, ppm_axis_arg, skip):
        return (
            {i: spec.copy() for i, spec in phased.items()},
            pivots.copy(),
            pivot_ppm.copy(),
            [record.copy() for record in records],
            False,
        )

    monkeypatch.setattr(
        phasing,
        "_phase_setup",
        fake_phase_setup
    )

    return unphased, ppm_axis

@pytest.fixture
def gui_controller(monkeypatch):

    sliders = {}
    buttons = {}
    actions = []

    OriginalSlider = phasing.Slider
    OriginalButton = phasing.Button

    def slider_factory(ax, label, *args, **kwargs):

        slider = OriginalSlider(
            ax, label, *args, **kwargs
        )

        sliders[label] = slider

        return slider

    def button_factory(ax, label, *args, **kwargs):

        button = OriginalButton(
            ax, label, *args, **kwargs
        )

        original_on_clicked = button.on_clicked

        def register_callback(callback):
            buttons[label] = callback
            return original_on_clicked(callback)

        button.on_clicked = register_callback

        return button

    monkeypatch.setattr(
        phasing,
        "Slider",
        slider_factory
    )

    monkeypatch.setattr(
        phasing,
        "Button",
        button_factory
    )

    def fake_event_loop(self, timeout):
        if not actions:
            raise AssertionError(
                "No simulated GUI action available."
            )

        action = actions.pop(0)
        action(sliders, buttons)

    monkeypatch.setattr(
        FigureCanvasBase,
        "start_event_loop",
        fake_event_loop
    )

    return sliders, buttons, actions

class TestPhaseSpectraSlider:
    """Integration tests for interactive NMR phasing."""

    def test_phase_propagation(
        self,
        phasing_data,
        gui_controller
    ):
        """Accepted manual phase must propagate to subsequent spectra."""

        unphased, ppm_axis = phasing_data
        _, _, actions = gui_controller

        def correct_first_spectrum(sliders, buttons):

            sliders["p0 (°)"].set_val(30.0)
            sliders["p1 (°)"].set_val(60.0)

            buttons["Accept"](None)

        def check_second_spectrum(sliders, buttons):

            assert np.isclose(
                sliders["p0 (°)"].val, 30.0
            )

            assert np.isclose(
                sliders["p1 (°)"].val, 60.0
            )

            buttons["Accept"](None)

        def check_third_spectrum(sliders, buttons):

            assert np.isclose(
                sliders["p0 (°)"].val, 30.0
            )

            assert np.isclose(
                sliders["p1 (°)"].val, 60.0
            )

            buttons["Accept"](None)

        actions.extend([
            correct_first_spectrum,
            check_second_spectrum,
            check_third_spectrum,
        ])

        phased, records = phasing.phase_spectra_slider(
            unphased,
            sat_trans_hz=[-100, 0, 100],
            source_type="ts",
            folder_label="test",
            ppm_axis=ppm_axis,
        )

        for i in range(3):

            expected = phasing._apply_phase_pivot(
                unphased[i][::-1],
                30.0,
                60.0,
                40
            )

            np.testing.assert_allclose(
                phased[i],
                expected,
                rtol=1e-12,
                atol=1e-12
            )

            assert records[i]["mode"] == "manual"

        def test_apply_to_all(
            self,
            phasing_data,
            gui_controller
        ):
            """Apply to all must phase every remaining spectrum."""

            unphased, ppm_axis = phasing_data
            _, _, actions = gui_controller

            def apply_to_all(sliders, buttons):

                sliders["p0 (°)"].set_val(45.0)
                sliders["p1 (°)"].set_val(120.0)

                buttons["Apply to all"](None)

            actions.append(apply_to_all)

            phased, records = phasing.phase_spectra_slider(
                unphased,
                sat_trans_hz=[-100, 0, 100],
                source_type="ts",
                folder_label="test",
                ppm_axis=ppm_axis,
            )

            for i in range(3):

                expected = phasing._apply_phase_pivot(
                    unphased[i][::-1],
                    45.0,
                    120.0,
                    40
                )

                np.testing.assert_allclose(
                    phased[i],
                    expected,
                    rtol=1e-12,
                    atol=1e-12
                )

                assert records[i]["mode"] == "manual"

                assert np.isclose(
                    records[i]["p0"], 45.0
                )

                assert np.isclose(
                    records[i]["p1"], 120.0
                )

        def test_accept_auto_preserves_autophase(
            self,
            phasing_data,
            gui_controller
        ):
            """Accepting autophase must not activate manual propagation."""

            unphased, ppm_axis = phasing_data
            _, _, actions = gui_controller

            actions.extend([
                lambda s, b: b["Accept"](None),
                lambda s, b: b["Accept"](None),
                lambda s, b: b["Accept"](None),
            ])

            phased, records = phasing.phase_spectra_slider(
                unphased,
                sat_trans_hz=[-100, 0, 100],
                source_type="ts",
                folder_label="test",
                ppm_axis=ppm_axis,
            )

            for i in range(3):

                assert records[i]["mode"] == "auto"

                np.testing.assert_allclose(
                    phased[i],
                    unphased[i][::-1],
                    rtol=1e-12,
                    atol=1e-12
                )

# ----------------------------------------------------------------------
# Tests for _gamma_upper_bound
# ----------------------------------------------------------------------
class TestGammaUpperBound:
    """Pure-function tests for the constrained-Lorentzian gamma bound."""

    @staticmethod
    def _bound_from_point(A, xi, yi, y_min):
        """Analytic bound implied by a single data point (yi > y_min, xi != 0)."""
        return np.sqrt((A - yi) * xi**2 / (yi - y_min))

    def test_returns_inf_when_no_valid_points(self):
        """All points are filtered out (xi == 0 or yi <= y_min) -> no bound."""
        x = np.array([0.0, 1.0, 2.0, 3.0])
        y = np.array([5.0, 0.0, -1.0, -2.0])
        assert _gamma_upper_bound(A=10.0, x=x, y=y, y_min=0.0) == np.inf

    def test_returns_inf_on_empty_arrays(self):
        assert _gamma_upper_bound(
            A=1.0,
            x=np.array([]),
            y=np.array([]),
            y_min=0.0,
        ) == np.inf

    def test_returns_zero_when_bound_sq_is_non_positive(self):
        """If A <= yi for any point, bound_sq <= 0 -> 0.0 returned."""
        x = np.array([1.0])
        y = np.array([2.0])
        # A=1 <= y=2, y_min=0 -> (1-2)*1/(2-0) = -0.5 -> 0.0
        assert _gamma_upper_bound(A=1.0, x=x, y=y, y_min=0.0) == 0.0

    def test_single_valid_point(self):
        """Bound equals the analytic value for one point."""
        x = np.array([1.0])
        y = np.array([5.0])
        A, y_min = 10.0, 0.0
        expected = self._bound_from_point(A, 1.0, 5.0, y_min)  # sqrt(1) = 1.0
        assert _gamma_upper_bound(A, x, y, y_min) == pytest.approx(expected)

    def test_returns_minimum_across_points(self):
        """With multiple points, the bound is the tightest (minimum)."""
        A, y_min = 10.0, 0.0
        x = np.array([1.0, 2.0])
        y = np.array([5.0, 8.0])
        b1 = self._bound_from_point(A, 1.0, 5.0, y_min)  # sqrt(1) = 1.0
        b2 = self._bound_from_point(A, 2.0, 8.0, y_min)  # sqrt(1) = 1.0
        assert _gamma_upper_bound(A, x, y, y_min) == pytest.approx(min(b1, b2))

    def test_zero_and_sub_y_min_points_are_skipped(self):
        """Points with xi == 0, yi == 0, or yi <= y_min must not constrain."""
        A, y_min = 10.0, 0.0
        # Valid point (1, 5) -> bound = 1.0
        # xi=0 -> skipped
        # yi=0 -> skipped (also yi <= y_min)
        # yi=-2 -> skipped
        x = np.array([1.0, 0.0, 2.0, 3.0])
        y = np.array([5.0, 3.0, 0.0, -2.0])
        assert _gamma_upper_bound(A, x, y, y_min) == pytest.approx(1.0)


# ----------------------------------------------------------------------
# Tests for estimate_constrained_lorentzian
# ----------------------------------------------------------------------
class TestEstimateConstrainedLorentzian:
    """End-to-end tests for the constrained Lorentzian fit."""

    @staticmethod
    def _make_lorentzian_data(A, gamma, y_min, x):
        y = A - (A - y_min) * gamma**2 / (gamma**2 + x**2)
        return np.asarray(x, dtype=float), y

    def test_recovers_known_parameters(self):
        """Clean synthetic data: recover A and gamma within tolerance."""
        A_true, gamma_true, y_min_true = 10.0, 1.0, 0.0
        x = np.linspace(-5.0, 5.0, 51)
        _, y = self._make_lorentzian_data(A_true, gamma_true, y_min_true, x)

        A_opt, gamma_opt = estimate_constrained_lorentzian(x, y)

        assert A_opt == pytest.approx(A_true, rel=0.05)
        assert gamma_opt == pytest.approx(gamma_true, rel=0.05)

        # The fitted curve must reproduce the data well.
        y_pred = constrained_lorentzian(x, A_opt, gamma_opt, np.min(y))
        assert np.allclose(y_pred, y, atol=0.05)

    def test_recovers_parameters_with_nonzero_y_min(self):
        """y_min != 0: the baseline must not break the recovery."""
        A_true, gamma_true, y_min_true = 5.0, 0.5, 1.0
        x = np.linspace(-4.0, 4.0, 41)
        _, y = self._make_lorentzian_data(A_true, gamma_true, y_min_true, x)

        A_opt, gamma_opt = estimate_constrained_lorentzian(x, y)

        assert A_opt == pytest.approx(A_true, rel=0.05)
        assert gamma_opt == pytest.approx(gamma_true, rel=0.05)

    def test_degenerate_constant_y_returns_early(self):
        """y_max == y_min -> (y_max, 0.0) without entering the optimiser."""
        x = np.linspace(-1.0, 1.0, 11)
        y = np.full_like(x, 3.0)

        A_opt, gamma_opt = estimate_constrained_lorentzian(x, y)

        assert A_opt == 3.0
        assert gamma_opt == 0.0

    def test_does_not_raise_on_unsorted_x(self):
        """
        Regression guard: the function must not depend on x being sorted
        (the Lorentzian model is evaluated pointwise, not integrated).

        If the assignments of x/y/y_min/y_max are moved below the nested
        `def`s, this test fails with NameError (the old late-binding bug).
        """
        A_true, gamma_true, y_min_true = 8.0, 0.7, 0.0
        x = np.linspace(-3.0, 3.0, 31)
        rng = np.random.default_rng(seed=0)
        rng.shuffle(x)
        _, y = self._make_lorentzian_data(A_true, gamma_true, y_min_true, x)

        A_opt, gamma_opt = estimate_constrained_lorentzian(x, y)

        assert np.isfinite(A_opt)
        assert np.isfinite(gamma_opt)
        assert A_opt >= np.max(y)  # hard constraint in the code

    def test_zero_gamma_branch_via_monkeypatch(self, monkeypatch):
        """
        Force the `gamma_max <= 0` branch after best_A by monkeypatching
        _gamma_upper_bound. The function must return (best_A, 0.0) instead
        of calling minimize_scalar with an empty/inverted interval.
        """
        import fitting

        calls = {"n": 0}

        def fake_bound(A, x, y, y_min):
            calls["n"] += 1
            return 0.0

        monkeypatch.setattr(fitting, "_gamma_upper_bound", fake_bound)

        x = np.linspace(-1.0, 1.0, 11)
        y = 1.0 / (1.0 + x**2)
        A_opt, gamma_opt = estimate_constrained_lorentzian(x, y)

        assert gamma_opt == 0.0
        assert np.isfinite(A_opt)
        assert calls["n"] >= 1     

# ----------------------------------------------------------------------
# Tests for estimate_constrained_sigmoid
# ----------------------------------------------------------------------
class TestEstimateConstrainedSigmoid:
    """End-to-end tests for the constrained sigmoid fit."""

    def test_recovers_known_curve(self):
        """Clean synthetic data: the fitted curve reproduces the input."""
        L_true, R_true, tau_true, x0 = 2.0, 0.5, 1.0, 0.0
        x = np.linspace(-6.0, 6.0, 61)
        y = constrained_sigmoid(x, L_true, R_true, tau_true, x0=x0)

        L_opt, R_opt, tau_opt = estimate_constrained_sigmoid(x, y, x0=x0)

        # The fitted curve must reproduce the data well.
        y_pred = constrained_sigmoid(x, L_opt, R_opt, tau_opt, x0=x0)
        assert np.allclose(y_pred, y, atol=0.05)

        # And the parameters must be close to the true ones.
        assert L_opt == pytest.approx(L_true, rel=0.1)
        assert R_opt == pytest.approx(R_true, rel=0.1)
        assert tau_opt == pytest.approx(tau_true, rel=0.1)

    def test_fit_curve_stays_above_data(self):
        """Hard constraint of the model: the fit must not dip below y."""
        L_true, R_true, tau_true = 3.0, 1.0, 0.8
        x = np.linspace(-4.0, 4.0, 41)
        y = constrained_sigmoid(x, L_true, R_true, tau_true)

        L_opt, R_opt, tau_opt = estimate_constrained_sigmoid(x, y)

        y_pred = constrained_sigmoid(x, L_opt, R_opt, tau_opt)
        assert np.all(y_pred >= y - 1e-6)

    def test_zero_range_returns_fallback(self, capsys):
        """All x coincide: no crash, warning printed, tau = tau_min."""
        x = np.array([1.0, 1.0, 1.0])
        y = np.array([1.0, 2.0, 3.0])

        L_opt, R_opt, tau_opt = estimate_constrained_sigmoid(x, y)

        assert tau_opt == pytest.approx(1e-6)
        assert np.isfinite(L_opt)
        assert np.isfinite(R_opt)

        captured = capsys.readouterr()
        assert "zero range" in captured.out

    def test_tiny_range_does_not_crash(self):
        """
        x_range = 1e-8 < tau_min = 1e-6: the defensive guard
        (tau_max = max(x_range*10, tau_min*10)) must keep the bounds
        valid and prevent minimize_scalar from raising.
        """
        x = np.array([0.0, 1e-8])
        y = np.array([1.0, 2.0])

        L_opt, R_opt, tau_opt = estimate_constrained_sigmoid(x, y)

        assert np.isfinite(L_opt)
        assert np.isfinite(R_opt)
        assert tau_opt > 0

    def test_empty_input_raises(self):
        with pytest.raises(ValueError, match="non-empty"):
            estimate_constrained_sigmoid(np.array([]), np.array([]))

    def test_shape_mismatch_raises(self):
        with pytest.raises(ValueError, match="same shape"):
            estimate_constrained_sigmoid(
                np.array([1.0, 2.0, 3.0]),
                np.array([1.0, 2.0]),
            )

    def test_non_finite_x_raises(self):
        with pytest.raises(ValueError, match="finite"):
            estimate_constrained_sigmoid(
                np.array([0.0, np.nan, 1.0]),
                np.array([1.0, 2.0, 3.0]),
            )

    def test_non_finite_y_raises(self):
        with pytest.raises(ValueError, match="finite"):
            estimate_constrained_sigmoid(
                np.array([0.0, 1.0, 2.0]),
                np.array([1.0, np.inf, 3.0]),
            )

# ----------------------------------------------------------------------
# Tests for constrained_sigmoid
# ----------------------------------------------------------------------
class TestConstrainedSigmoid:
    """Pure-function tests for the constrained sigmoid model."""

    def test_rejects_zero_tau(self):
        """tau=0 would be a step function, not representable in closed form."""
        with pytest.raises(ValueError, match="tau > 0"):
            constrained_sigmoid(np.array([0.0, 1.0]), 2.0, 0.5, 0.0)

    def test_rejects_negative_tau(self):
        with pytest.raises(ValueError, match="tau > 0"):
            constrained_sigmoid(np.array([0.0, 1.0]), 2.0, 0.5, -1.0)

    # (opzionale, ma a costo quasi zero)

    def test_asymptotes(self):
        """As x -> +inf the curve tends to L; as x -> -inf, to R."""
        x = np.array([-100.0, 100.0])
        y = constrained_sigmoid(x, L=2.0, R=0.5, tau=1.0, x0=0.0)
        assert y[0] == pytest.approx(0.5, abs=1e-10)
        assert y[1] == pytest.approx(2.0, abs=1e-10)

    def test_center_value_is_midpoint(self):
        """At x == x0 the sigmoid equals (L + R) / 2."""
        y = constrained_sigmoid(np.array([0.0]), L=2.0, R=0.5, tau=1.0, x0=0.0)
        assert y[0] == pytest.approx((2.0 + 0.5) / 2.0)

    def test_x0_shifts_curve(self):
        """Changing x0 by d shifts the curve by d along x."""
        x = np.linspace(-5.0, 5.0, 21)
        y1 = constrained_sigmoid(x, 2.0, 0.5, 1.0, x0=1.0)
        # y1(x) == y0(x - 1) per ogni x
        y0_shifted = constrained_sigmoid(x - 1.0, 2.0, 0.5, 1.0, x0=0.0)
        assert np.allclose(y1, y0_shifted)
        