"""Proposal-scale calibrated model, parameter sensitivity, and dynamic proxy."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .experiments import (
    BASE_SEED,
    _record_result,
    generate_balanced_scenarios,
    noisy_measurement_curve,
    run_primary,
    summarize,
)
from .proposal_model import ProposalArrayModel, fit_double_diode_stc
from .trackers import PSOTracker, SuGDTracker


RSH_SENSITIVITY_OHM = (415.405, 1000.0, 5000.0)


def build_proposal_curves(
    scenarios: pd.DataFrame,
    model: ProposalArrayModel | None = None,
    num_points: int = 5000,
) -> list[dict[str, Any]]:
    active_model = model or ProposalArrayModel()
    curves: list[dict[str, Any]] = []
    for metadata in scenarios.to_dict(orient="records"):
        irradiance = np.asarray(
            [metadata[f"G_cell_{cell:02d}"] for cell in range(1, 55)]
        )
        temperature = np.asarray(
            [metadata[f"T_cell_{cell:02d}"] for cell in range(1, 55)]
        )
        curve = active_model.generate_array_curve(
            irradiance, temperature, num_points=num_points
        )
        curves.append({"metadata": metadata, "curve": curve})
    return curves


def run_rsh_sensitivity(
    scenarios: pd.DataFrame, output_dir: Path, num_points: int = 3000
) -> pd.DataFrame:
    """Measure fitted parameter and MPP sensitivity to unreported shunt R."""
    records: list[dict[str, object]] = []
    for rsh in RSH_SENSITIVITY_OHM:
        model = ProposalArrayModel(fit=fit_double_diode_stc(shunt_resistance_ohm=rsh))
        for item in build_proposal_curves(scenarios, model, num_points):
            curve = item["curve"]
            records.append(
                {
                    "experiment_id": item["metadata"]["experiment_id"],
                    "scenario_type": item["metadata"]["scenario_type"],
                    "assumed_rsh_module_ohm": rsh,
                    "fitted_rs_module_ohm": model.fit.series_resistance_ohm,
                    "fitted_iph_a": model.fit.photocurrent_a,
                    "fitted_io1_a": model.fit.saturation_current_1_a,
                    "fitted_io2_a": model.fit.saturation_current_2_a,
                    "array_v_mpp": curve["mpp"][0],
                    "array_p_mpp_w": curve["mpp"][2],
                    "fit_max_abs_normalized_residual": max(
                        abs(value) for value in model.fit.normalized_fit_residuals
                    ),
                }
            )
    result = pd.DataFrame.from_records(records)
    baseline = result[result.assumed_rsh_module_ohm == RSH_SENSITIVITY_OHM[0]][
        ["experiment_id", "array_p_mpp_w"]
    ].rename(columns={"array_p_mpp_w": "baseline_array_p_mpp_w"})
    result = result.merge(baseline, on="experiment_id", validate="many_to_one")
    result["mpp_power_delta_pct_vs_baseline"] = (
        100.0
        * (result["array_p_mpp_w"] - result["baseline_array_p_mpp_w"])
        / result["baseline_array_p_mpp_w"]
    )
    result.to_csv(output_dir / "rsh_sensitivity.csv", index=False)
    return result


def run_grid_convergence(
    scenarios: pd.DataFrame,
    output_dir: Path,
    resolutions: tuple[int, ...] = (2500, 5000, 10000),
) -> pd.DataFrame:
    if len(resolutions) < 2 or any(points < 2 for points in resolutions):
        raise ValueError("Grid convergence needs at least two valid resolutions.")
    records: list[dict[str, object]] = []
    model = ProposalArrayModel()
    for metadata in scenarios.to_dict(orient="records"):
        irradiance = np.asarray(
            [metadata[f"G_cell_{cell:02d}"] for cell in range(1, 55)]
        )
        temperature = np.asarray(
            [metadata[f"T_cell_{cell:02d}"] for cell in range(1, 55)]
        )
        for points in resolutions:
            curve = model.generate_array_curve(irradiance, temperature, points)
            records.append(
                {
                    "experiment_id": metadata["experiment_id"],
                    "scenario_type": metadata["scenario_type"],
                    "num_points": points,
                    "array_v_mpp": curve["mpp"][0],
                    "array_p_mpp_w": curve["mpp"][2],
                }
            )
    result = pd.DataFrame.from_records(records)
    reference = result[result.num_points == max(resolutions)][
        ["experiment_id", "array_v_mpp", "array_p_mpp_w"]
    ].rename(
        columns={
            "array_v_mpp": "reference_array_v_mpp",
            "array_p_mpp_w": "reference_array_p_mpp_w",
        }
    )
    result = result.merge(reference, on="experiment_id", validate="many_to_one")
    result["voltage_error_v"] = result["array_v_mpp"] - result["reference_array_v_mpp"]
    result["power_error_pct"] = (
        100.0
        * (result["array_p_mpp_w"] - result["reference_array_p_mpp_w"])
        / result["reference_array_p_mpp_w"]
    )
    result.to_csv(output_dir / "grid_convergence.csv", index=False)
    return result


def _simulate_voltage_actuator(
    true_curve: dict[str, object],
    voltage_start: float,
    voltage_target: float,
    duration_s: float = 2.0,
    step_s: float = 0.02,
    time_constant_s: float = 0.15,
    slew_limit_v_per_s: float = 300.0,
) -> tuple[float, float, float, np.ndarray]:
    """Simulate a bounded first-order voltage loop and integrate harvested energy."""
    voltage_curve = np.asarray(true_curve["voltage"], dtype=float)
    current_curve = np.asarray(true_curve["current"], dtype=float)
    reference_power = float(np.max(np.asarray(true_curve["power"], dtype=float)))
    state = float(np.clip(voltage_start, voltage_curve[0], voltage_curve[-1]))
    voltages: list[float] = []
    powers: list[float] = []
    for _ in range(int(round(duration_s / step_s))):
        desired_change = (voltage_target - state) * step_s / time_constant_s
        state += float(
            np.clip(
                desired_change,
                -slew_limit_v_per_s * step_s,
                slew_limit_v_per_s * step_s,
            )
        )
        state = float(np.clip(state, voltage_curve[0], voltage_curve[-1]))
        current = float(np.interp(state, voltage_curve, current_curve))
        voltages.append(state)
        powers.append(state * current)
    power_samples = np.asarray(powers)
    energy_j = float(np.sum(power_samples) * step_s)
    ideal_energy_j = reference_power * duration_s
    efficiency = 100.0 * energy_j / ideal_energy_j if ideal_energy_j else 0.0
    settled_index = None
    threshold = reference_power * 0.99
    for index in range(max(0, len(power_samples) - 5)):
        if np.all(power_samples[index : index + 5] >= threshold):
            settled_index = index
            break
    settle_time = float("nan") if settled_index is None else settled_index * step_s
    return energy_j, efficiency, settle_time, np.asarray(voltages)


def run_dynamic_actuator_proxy(
    scenarios: pd.DataFrame,
    output_dir: Path,
    trials: int = 30,
    snr_db: int = 40,
) -> pd.DataFrame:
    """Model irradiance transitions and actuator response for one case/regime.

    The optimizer sees a model-generated noisy P-V curve at each environmental
    transition. The actuator trajectory is simulated at finite bandwidth and
    slew rate. This is a receding-horizon curve-oracle proxy, not a sensor-only
    real-time converter implementation.
    """
    representatives = (
        scenarios.groupby("scenario_type", sort=False, as_index=False)
        .first()
        .reset_index(drop=True)
    )
    module = ProposalArrayModel()
    profiles = ((0.35, 0.0), (1.0, 5.0), (0.55, 12.0), (1.1, 8.0), (0.3, 2.0))
    records: list[dict[str, object]] = []
    for scenario_index, metadata in enumerate(representatives.to_dict(orient="records")):
        base_irradiance = np.asarray(
            [metadata[f"G_cell_{cell:02d}"] for cell in range(1, 55)], dtype=float
        )
        base_temperature = np.asarray(
            [metadata[f"T_cell_{cell:02d}"] for cell in range(1, 55)], dtype=float
        )
        transition_curves = [
            module.generate_array_curve(
                base_irradiance * irradiance_factor,
                base_temperature + temperature_offset,
                num_points=3500,
            )
            for irradiance_factor, temperature_offset in profiles
        ]
        for trial in range(trials):
            for algorithm in ("PSO", "SuGD"):
                previous_voltage = 0.0
                energy_total = 0.0
                ideal_energy_total = 0.0
                transitions: list[dict[str, object]] = []
                elapsed_total = 0.0
                for transition, ((irradiance_factor, temperature_offset), true_curve) in enumerate(
                    zip(profiles, transition_curves)
                ):
                    seed = (
                        BASE_SEED
                        + scenario_index * 100_000
                        + trial * 1_000
                        + transition
                    )
                    observed = noisy_measurement_curve(true_curve, snr_db, seed)
                    tracker = (
                        PSOTracker(seed=seed)
                        if algorithm == "PSO"
                        else SuGDTracker()
                    )
                    start = time.perf_counter()
                    result = (
                        tracker.optimize(observed, spread_init=False)
                        if algorithm == "PSO"
                        else tracker.optimize(observed)
                    )
                    elapsed_total += time.perf_counter() - start
                    energy, efficiency, settle_time, trajectory = _simulate_voltage_actuator(
                        true_curve, previous_voltage, float(result["v_gmpp"])
                    )
                    energy_total += energy
                    ideal_energy_total += (
                        float(np.max(np.asarray(true_curve["power"], dtype=float))) * 2.0
                    )
                    previous_voltage = float(trajectory[-1])
                    transitions.append(
                        {
                            "transition": transition,
                            "irradiance_factor": irradiance_factor,
                            "temperature_offset_c": temperature_offset,
                            "target_voltage": float(result["v_gmpp"]),
                            "realized_energy_j": energy,
                            "ideal_energy_j": float(
                                np.max(np.asarray(true_curve["power"], dtype=float)) * 2.0
                            ),
                            "segment_efficiency_pct": efficiency,
                            "settle_time_s": settle_time,
                        }
                    )
                records.append(
                    {
                        "experiment_id": metadata["experiment_id"],
                        "scenario_type": metadata["scenario_type"],
                        "algorithm": algorithm,
                        "trial": trial,
                        "snr_db": snr_db,
                        "energy_j": energy_total,
                        "ideal_energy_j": ideal_energy_total,
                        "energy_efficiency_pct": 100.0
                        * energy_total
                        / ideal_energy_total,
                        "median_segment_settle_time_s": float(
                            np.nanmedian(
                                [item["settle_time_s"] for item in transitions]
                            )
                        ),
                        "optimizer_runtime_ms": elapsed_total * 1000.0,
                        "transitions": json.dumps(transitions),
                    }
                )
    frame = pd.DataFrame.from_records(records)
    frame.to_csv(output_dir / "dynamic_actuator_runs.csv", index=False)
    summary = (
        frame.groupby(["scenario_type", "algorithm"], sort=False)
        .agg(
            runs=("trial", "size"),
            mean_energy_efficiency_pct=("energy_efficiency_pct", "mean"),
            median_energy_efficiency_pct=("energy_efficiency_pct", "median"),
            median_settle_time_s=("median_segment_settle_time_s", "median"),
            median_optimizer_runtime_ms=("optimizer_runtime_ms", "median"),
        )
        .reset_index()
    )
    summary.to_csv(output_dir / "dynamic_actuator_summary.csv", index=False)
    return frame


def run_proposal_study(output_dir: Path, trials: int = 30) -> dict[str, Any]:
    output_dir.mkdir(parents=True, exist_ok=True)
    scenarios = generate_balanced_scenarios(seed=123)
    model = ProposalArrayModel()
    curves = build_proposal_curves(scenarios, model)
    primary = run_primary(curves, output_dir, trials)
    report = summarize(
        primary,
        pd.DataFrame(columns=["experiment_id", "success"]),
        output_dir,
    )
    rsh_sensitivity = run_rsh_sensitivity(scenarios, output_dir)
    grid_convergence = run_grid_convergence(scenarios, output_dir)
    dynamic = run_dynamic_actuator_proxy(scenarios, output_dir, trials=min(trials, 30))
    report.update(
        {
            "model": "54-cell fitted double-diode module, identical 10s40p array",
            "stc_specs_source": "proposal table, not independently verified datasheet",
            "assumed_ideality_factors": [model.fit.ideality_1, model.fit.ideality_2],
            "assumed_rsh_module_ohm": model.fit.shunt_resistance_ohm,
            "balanced_scenario_seed": 123,
            "dynamic_proxy_rows": len(dynamic),
            "rsh_sensitivity_power_delta_pct_range": [
                float(rsh_sensitivity["mpp_power_delta_pct_vs_baseline"].min()),
                float(rsh_sensitivity["mpp_power_delta_pct_vs_baseline"].max()),
            ],
            "grid_convergence_max_abs_power_error_pct_vs_10000": float(
                grid_convergence[grid_convergence.num_points < 10000][
                    "power_error_pct"
                ].abs().max()
            ),
            "grid_convergence_max_abs_voltage_error_v_vs_10000": float(
                grid_convergence[grid_convergence.num_points < 10000][
                    "voltage_error_v"
                ].abs().max()
            ),
            "remaining_constraints": [
                "Exact KD213GX-LP manufacturer diode parameters and I-V curves unavailable.",
                "Dynamic actuator settings are simulation assumptions, not identified hardware.",
                "The optimizer accesses model-generated curves at every environmental step.",
                "No experimental controller, converter, or field validation is included.",
            ],
        }
    )
    (output_dir / "proposal_summary.json").write_text(json.dumps(report, indent=2) + "\n")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("results/proposal_model"))
    parser.add_argument("--trials", type=int, default=30)
    args = parser.parse_args()
    print(json.dumps(run_proposal_study(args.output, args.trials), indent=2))


if __name__ == "__main__":
    main()

