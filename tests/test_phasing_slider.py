import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.backend_bases import FigureCanvasBase
import numpy as np
import pytest

import processing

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
        processing,
        "_phase_setup",
        fake_phase_setup
    )

    return unphased, ppm_axis

@pytest.fixture
def gui_controller(monkeypatch):

    sliders = {}
    buttons = {}
    actions = []

    OriginalSlider = processing.Slider
    OriginalButton = processing.Button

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
        processing,
        "Slider",
        slider_factory
    )

    monkeypatch.setattr(
        processing,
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
        sliders, buttons, actions = gui_controller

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

        phased, records = processing.phase_spectra_slider(
            unphased,
            sat_trans_hz=[-100, 0, 100],
            source_type="ts",
            folder_label="test",
            ppm_axis=ppm_axis,
        )

        for i in range(3):

            expected = processing._apply_phase_pivot(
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
            sliders, buttons, actions = gui_controller

            def apply_to_all(sliders, buttons):

                sliders["p0 (°)"].set_val(45.0)
                sliders["p1 (°)"].set_val(120.0)

                buttons["Apply to all"](None)

            actions.append(apply_to_all)

            phased, records = processing.phase_spectra_slider(
                unphased,
                sat_trans_hz=[-100, 0, 100],
                source_type="ts",
                folder_label="test",
                ppm_axis=ppm_axis,
            )

            for i in range(3):

                expected = processing._apply_phase_pivot(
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
            sliders, buttons, actions = gui_controller

            actions.extend([
                lambda s, b: b["Accept"](None),
                lambda s, b: b["Accept"](None),
                lambda s, b: b["Accept"](None),
            ])

            phased, records = processing.phase_spectra_slider(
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