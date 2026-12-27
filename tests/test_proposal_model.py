import numpy as np
import pytest

from mppt_study.proposal_model import (
    KD213GXLPSTC,
    ProposalArrayModel,
    fit_double_diode_stc,
)


def test_double_diode_fit_matches_proposal_stc_constraints():
    specs = KD213GXLPSTC()
    fit = fit_double_diode_stc(specs)
    assert max(abs(value) for value in fit.normalized_fit_residuals) < 1e-8
    assert fit.photocurrent_a == pytest.approx(specs.i_sc_a, rel=0.01)
    assert fit.series_resistance_ohm > 0
    assert fit.saturation_current_1_a > 0
    assert fit.saturation_current_2_a > 0


def test_proposal_array_model_reproduces_scaled_stc_mpp():
    model = ProposalArrayModel()
    curve = model.generate_array_curve(
        np.full(54, 1000.0),
        np.full(54, 25.0),
        num_points=8000,
    )
    expected_array_power = 213.15 * 10 * 40
    assert curve["mpp"][0] == pytest.approx(29.0 * 10, abs=0.04)
    assert curve["mpp"][1] == pytest.approx(7.35 * 40, abs=0.05)
    assert curve["mpp"][2] == pytest.approx(expected_array_power, rel=0.002)


def test_cell_level_shading_changes_the_proposal_array_curve():
    model = ProposalArrayModel()
    temperature = np.full(54, 25.0)
    uniform = model.generate_array_curve(np.full(54, 1000.0), temperature, 1200)
    shaded_irradiance = np.full(54, 1000.0)
    shaded_irradiance[7] = 100.0
    shaded = model.generate_array_curve(shaded_irradiance, temperature, 1200)
    assert shaded["mpp"][2] < uniform["mpp"][2]


def test_double_diode_fit_exposes_assumed_rsh_not_a_hidden_fixed_value():
    low = fit_double_diode_stc(shunt_resistance_ohm=415.405)
    high = fit_double_diode_stc(shunt_resistance_ohm=5000.0)
    assert low.shunt_resistance_ohm == 415.405
    assert high.shunt_resistance_ohm == 5000.0
    assert low.series_resistance_ohm != pytest.approx(high.series_resistance_ohm)
