import numpy as np
import pytest

from mppt_study.experiments import noisy_measurement_curve
from mppt_study.trackers import PSOTracker, SuGDTracker


def _curve(voltage_scale=1.0, power_scale=1.0):
    voltage = np.linspace(0.0, 1.0, 201) * voltage_scale
    power = np.maximum(0.0, 1.0 - 4.0 * (voltage / voltage_scale - 0.72) ** 2)
    current = power / np.maximum(voltage, 0.01 * voltage_scale)
    return {
        "voltage": voltage,
        "current": current * power_scale,
        "power": power * power_scale,
    }


def test_pso_is_seed_reproducible_and_respects_voltage_domain():
    curve = _curve()
    first = PSOTracker(seed=17).optimize(curve)
    second = PSOTracker(seed=17).optimize(curve)
    assert first["v_gmpp"] == second["v_gmpp"]
    assert 0.0 <= first["v_gmpp"] <= 1.0
    assert first["fitness_evaluations"] == 12 * 35


def test_normalized_sugd_is_invariant_to_voltage_and_power_units():
    base = SuGDTracker().optimize(_curve())
    scaled = SuGDTracker().optimize(_curve(voltage_scale=360.0, power_scale=1000.0))
    assert scaled["v_gmpp"] == pytest.approx(base["v_gmpp"] * 360.0, rel=1e-8)
    assert scaled["fitness_evaluations"] == base["fitness_evaluations"]


def test_sugd_returns_bounded_voltage_and_evaluation_count():
    result = SuGDTracker(max_iterations=20).optimize(_curve())
    assert 0.0 <= result["v_gmpp"] <= 1.0
    assert result["fitness_evaluations"] == result["iterations"] + 2
    assert result["stop_reason"] in {"tolerance", "stagnation", "iteration_limit"}


def test_noise_is_reproducible_and_snr_controls_noise_magnitude():
    curve = _curve()
    noisy_30 = noisy_measurement_curve(curve, 30, 123)
    noisy_50 = noisy_measurement_curve(curve, 50, 123)
    repeated = noisy_measurement_curve(curve, 30, 123)
    np.testing.assert_array_equal(noisy_30["power"], repeated["power"])
    assert np.mean(np.abs(noisy_30["power"] - curve["power"])) > np.mean(
        np.abs(noisy_50["power"] - curve["power"])
    )
