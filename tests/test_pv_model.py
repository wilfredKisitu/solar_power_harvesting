import numpy as np
import pytest

from mppt_study.pv_model import PVModuleConfig, PVSingleDiodeModel


def test_uniform_irradiance_curve_is_ordered_and_has_positive_mpp():
    model = PVSingleDiodeModel()
    curve = model.generate_partial_shading_curve(
        np.full(54, 1000.0),
        np.full(54, 25.0),
        substring_sizes=[18, 18, 18],
        num_points=400,
    )
    voltage = curve["voltage"]
    current = curve["current"]
    power = curve["power"]
    assert np.all(np.diff(voltage) > 0)
    assert voltage[0] == 0
    assert curve["mpp"][2] == pytest.approx(np.max(power))
    assert curve["mpp"][2] > 0
    assert current[0] > current[-1]


def test_partial_shading_reports_each_bypass_substring():
    model = PVSingleDiodeModel()
    irradiance = np.repeat([1000.0, 650.0, 300.0], 18)
    temperature = np.repeat([25.0, 28.0, 32.0], 18)
    curve = model.generate_partial_shading_curve(
        irradiance, temperature, [18, 18, 18], num_points=500
    )
    assert [item["cells"] for item in curve["substrings"]] == [18, 18, 18]
    assert [item["irradiance"] for item in curve["substrings"]] == [1000, 650, 300]
    assert curve["mpp"][2] > 0


def test_archived_first_case_mpp_is_reproduced():
    model = PVSingleDiodeModel()
    irradiance = np.full(54, 864.37)
    temperature = np.full(54, 33.17)
    curve = model.generate_partial_shading_curve(
        irradiance, temperature, [18, 18, 18], num_points=2500
    )
    assert curve["mpp"][0] == pytest.approx(25.40068145, abs=1e-7)
    assert curve["mpp"][2] == pytest.approx(166.4134170, abs=1e-6)


def test_invalid_partition_and_cell_inputs_are_rejected():
    model = PVSingleDiodeModel()
    with pytest.raises(ValueError, match="sum"):
        model.generate_partial_shading_curve(np.ones(54), np.ones(54), [18, 18])
    irradiance = np.ones(54)
    irradiance[0] = -1
    with pytest.raises(ValueError, match="non-negative"):
        model.generate_partial_shading_curve(irradiance, np.ones(54))


def test_configuration_rejects_nonphysical_resistance():
    with pytest.raises(ValueError, match="positive"):
        PVModuleConfig(r_sh=0)


def test_dark_array_and_fractional_substrings_are_rejected():
    model = PVSingleDiodeModel()
    with pytest.raises(ValueError, match="no usable voltage"):
        model.generate_partial_shading_curve(np.zeros(54), np.full(54, 25.0))
    with pytest.raises(ValueError, match="whole numbers"):
        model.generate_partial_shading_curve(
            np.ones(54), np.full(54, 25.0), [17.5, 18, 18.5]
        )

