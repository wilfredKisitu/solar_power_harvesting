"""Reproduce the 50-case MPPT benchmark, sensor-noise runs, and ablations."""

from __future__ import annotations

import argparse
import json
import time
from functools import lru_cache
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .pv_model import PVModuleConfig, PVSingleDiodeModel
from .trackers import PSOTracker, SuGDTracker


NOISE_LEVELS: tuple[int | None, ...] = (None, 50, 40, 30)
SUCCESS_TOLERANCE = 0.01
BASE_SEED = 20261227
BALANCED_SEED = 123


def load_scenarios(path: Path) -> pd.DataFrame:
    """Load and validate the cell-level controls supplied with the notebook."""
    data = pd.read_excel(path, sheet_name="All_Data")
    required = {
        "experiment_id",
        "scenario_type",
        "substring_sizes",
        *[f"G_cell_{cell:02d}" for cell in range(1, 55)],
        *[f"T_cell_{cell:02d}" for cell in range(1, 55)],
    }
    missing = required.difference(data.columns)
    if missing:
        raise ValueError(f"Scenario workbook is missing columns: {sorted(missing)}")
    if data["experiment_id"].duplicated().any():
        raise ValueError("Scenario identifiers must be unique.")
    if data.empty:
        raise ValueError("Scenario workbook contains no experiments.")
    return data


def _random_partition(
    rng: np.random.Generator, allowed: tuple[int, ...], min_blocks: int = 8
) -> list[int]:
    """Choose a random exact partition without an unbounded retry loop."""
    cell_count = PVModuleConfig().n_s
    smallest, largest = min(allowed), max(allowed)

    @lru_cache(maxsize=None)
    def possible(remaining: int, blocks: int) -> bool:
        if blocks == 0:
            return remaining == 0
        if remaining < blocks * smallest or remaining > blocks * largest:
            return False
        return any(
            size <= remaining and possible(remaining - size, blocks - 1)
            for size in allowed
        )

    feasible_counts = [
        count
        for count in range(min_blocks, cell_count // smallest + 1)
        if possible(cell_count, count)
    ]
    if not feasible_counts:
        raise ValueError("No valid substring partition exists for the requested sizes.")
    blocks = int(rng.choice(feasible_counts))
    remaining = cell_count
    partition: list[int] = []
    while blocks:
        choices = [
            size
            for size in allowed
            if size <= remaining and possible(remaining - size, blocks - 1)
        ]
        size = int(rng.choice(choices))
        partition.append(size)
        remaining -= size
        blocks -= 1
    return partition


def generate_balanced_scenarios(seed: int = 123) -> pd.DataFrame:
    """Build 10 reproducible controls for each of the five legacy regimes."""
    rng = np.random.default_rng(seed)
    records: list[dict[str, object]] = []
    cell_count = PVModuleConfig().n_s
    micro_irradiance = np.array([150, 250, 400, 550, 700, 850, 1000], dtype=float)
    categories = (
        "Uniform_Baseline",
        "Micro_shading_2_to_4_Cells",
        "Gradient_Multi_Step",
        "Alternating_Severe_Mismatch",
        "Clustered_Noisy_Mismatch",
    )
    for category_index, category in enumerate(categories):
        for replicate in range(10):
            if category_index == 0:
                sizes = [18, 18, 18]
                irradiance = np.full(cell_count, rng.uniform(400.0, 1000.0))
                temperature = np.full(cell_count, rng.uniform(20.0, 50.0))
            elif category_index == 1:
                sizes = _random_partition(rng, (2, 3, 4))
                irradiance = np.empty(cell_count)
                temperature = np.empty(cell_count)
                start = 0
                for size in sizes:
                    g = float(rng.choice(micro_irradiance))
                    temp = float(rng.uniform(25.0, 45.0) + (1000.0 - g) * 0.015)
                    irradiance[start : start + size] = g
                    temperature[start : start + size] = temp
                    start += size
            elif category_index == 2:
                sizes = _random_partition(rng, (2, 3, 4, 5, 6))
                levels = np.linspace(
                    rng.uniform(120.0, 300.0),
                    rng.uniform(900.0, 1050.0),
                    len(sizes),
                )
                if rng.random() > 0.5:
                    levels = levels[::-1]
                irradiance = np.empty(cell_count)
                temperature = np.empty(cell_count)
                start = 0
                for size, g in zip(sizes, levels):
                    irradiance[start : start + size] = g
                    temperature[start : start + size] = (
                        22.0 + 0.025 * g + rng.uniform(-3.0, 3.0)
                    )
                    start += size
            elif category_index == 3:
                sizes = _random_partition(rng, (2, 3, 4))
                levels = [
                    rng.uniform(850.0, 1000.0),
                    rng.uniform(450.0, 650.0),
                    rng.uniform(100.0, 280.0),
                ]
                irradiance = np.empty(cell_count)
                temperature = np.empty(cell_count)
                start = 0
                for index, size in enumerate(sizes):
                    g = float(np.clip(levels[index % 3] + rng.uniform(-25.0, 25.0), 50, 1100))
                    irradiance[start : start + size] = g
                    temperature[start : start + size] = rng.uniform(25.0, 60.0)
                    start += size
            else:
                sizes = _random_partition(rng, (2, 3, 4, 5, 6, 8, 9), min_blocks=6)
                irradiance = np.empty(cell_count)
                temperature = np.empty(cell_count)
                start = 0
                for size in sizes:
                    base_g = rng.uniform(150.0, 1000.0)
                    base_t = rng.uniform(20.0, 58.0)
                    irradiance[start : start + size] = np.clip(
                        base_g + rng.normal(0.0, 15.0, size), 50.0, 1100.0
                    )
                    temperature[start : start + size] = np.clip(
                        base_t + rng.normal(0.0, 2.0, size), 15.0, 75.0
                    )
                    start += size
            record: dict[str, object] = {
                "experiment_id": f"BAL_{category_index + 1}_{replicate + 1:02d}",
                "scenario_type": category,
                "substring_sizes": json.dumps(sizes),
            }
            record.update(
                {
                    f"G_cell_{cell + 1:02d}": float(irradiance[cell])
                    for cell in range(cell_count)
                }
            )
            record.update(
                {
                    f"T_cell_{cell + 1:02d}": float(temperature[cell])
                    for cell in range(cell_count)
                }
            )
            records.append(record)
    return pd.DataFrame.from_records(records)


def build_curves(data: pd.DataFrame, num_points: int = 2500) -> list[dict[str, Any]]:
    model = PVSingleDiodeModel(PVModuleConfig())
    irradiance_columns = [f"G_cell_{cell:02d}" for cell in range(1, 55)]
    temperature_columns = [f"T_cell_{cell:02d}" for cell in range(1, 55)]
    curves = []
    for row in data.to_dict(orient="records"):
        sizes = json.loads(row["substring_sizes"])
        curve = model.generate_partial_shading_curve(
            np.asarray([row[column] for column in irradiance_columns], dtype=float),
            np.asarray([row[column] for column in temperature_columns], dtype=float),
            substring_sizes=sizes,
            num_points=num_points,
        )
        curves.append({"metadata": row, "curve": curve})
    return curves


def noisy_measurement_curve(
    curve: dict[str, object], snr_db: int, seed: int
) -> dict[str, object]:
    """Perturb sensor voltage/current while retaining commanded voltage as abscissa."""
    if snr_db <= 0:
        raise ValueError("SNR must be positive.")
    voltage = np.asarray(curve["voltage"], dtype=float)
    current = np.asarray(curve["current"], dtype=float)
    rng = np.random.default_rng(seed)
    scale = 10.0 ** (snr_db / 20.0)
    observed_voltage = voltage + rng.normal(
        0.0, np.sqrt(np.mean(voltage**2)) / scale, voltage.size
    )
    observed_current = current + rng.normal(0.0, np.sqrt(np.mean(current**2)) / scale, current.size)
    measured_power = observed_voltage * observed_current
    return {
        "voltage": voltage,
        "current": observed_current,
        "power": measured_power,
    }


def _record_result(
    algorithm: str,
    result: dict[str, object],
    true_curve: dict[str, object],
    metadata: dict[str, object],
    snr_db: int | None,
    trial: int,
    elapsed_seconds: float,
    **variant: object,
) -> dict[str, object]:
    true_voltage = np.asarray(true_curve["voltage"], dtype=float)
    true_power = np.asarray(true_curve["power"], dtype=float)
    reference_power = float(np.max(true_power))
    tracked_voltage = float(result["v_gmpp"])
    realized_power = float(np.interp(tracked_voltage, true_voltage, true_power))
    efficiency = 100.0 * realized_power / reference_power if reference_power > 0 else 0.0
    history = result.get("history", {})
    best_voltage = np.asarray(history.get("best_voltage", [tracked_voltage]), dtype=float)
    path_power = np.interp(best_voltage, true_voltage, true_power)
    target = reference_power * (1.0 - SUCCESS_TOLERANCE)
    suffix_start = None
    if path_power.size and path_power[-1] >= target:
        for index in range(path_power.size):
            if np.all(path_power[index:] >= target):
                suffix_start = index
                break
    record: dict[str, object] = {
        "experiment_id": metadata["experiment_id"],
        "scenario_type": metadata["scenario_type"],
        "algorithm": algorithm,
        "snr_db": "noise_free" if snr_db is None else f"{snr_db}dB",
        "trial": trial,
        "true_v_gmpp": float(true_curve["mpp"][0]),
        "true_p_gmpp_w": reference_power,
        "tracked_v_gmpp": tracked_voltage,
        "estimated_p_gmpp_w": float(result["p_gmpp"]),
        "realized_p_gmpp_w": realized_power,
        "efficiency_pct": efficiency,
        "relative_power_error_pct": 100.0 * (reference_power - realized_power) / reference_power
        if reference_power > 0
        else 0.0,
        "success": bool(realized_power >= target),
        "convergence_iteration": suffix_start,
        "iterations": int(result["iterations"]),
        "fitness_evaluations": int(result["fitness_evaluations"]),
        "runtime_ms": elapsed_seconds * 1000.0,
        "stop_reason": result.get("stop_reason", "iteration_limit"),
    }
    record.update(variant)
    return record


def run_primary(
    scenarios: list[dict[str, Any]], output_dir: Path, trials: int = 30
) -> pd.DataFrame:
    if trials < 1:
        raise ValueError("Trial count must be positive.")
    records: list[dict[str, object]] = []
    for scenario_index, item in enumerate(scenarios):
        metadata, true_curve = item["metadata"], item["curve"]
        for noise_index, snr in enumerate(NOISE_LEVELS):
            for trial in range(trials):
                noise_seed = BASE_SEED + scenario_index * 100_000 + noise_index * 1_000 + trial
                observed_curve = (
                    true_curve
                    if snr is None
                    else noisy_measurement_curve(true_curve, snr, noise_seed)
                )
                pso = PSOTracker(seed=BASE_SEED + scenario_index * 10_000 + noise_index * 1_000 + trial)
                sugd = SuGDTracker()
                algorithms = [
                    ("PSO", pso, lambda: pso.optimize(observed_curve, spread_init=False)),
                    ("SuGD", sugd, lambda: sugd.optimize(observed_curve)),
                ]
                if trial % 2:
                    algorithms.reverse()
                for name, _, optimize in algorithms:
                    started = time.perf_counter()
                    result = optimize()
                    elapsed = time.perf_counter() - started
                    records.append(
                        _record_result(
                            name, result, true_curve, metadata, snr, trial, elapsed
                        )
                    )
        print(f"Processed primary curves: {scenario_index + 1}/{len(scenarios)}")
    frame = pd.DataFrame.from_records(records)
    frame.to_csv(output_dir / "tracking_runs.csv", index=False)
    return frame


def run_ablations(
    scenarios: list[dict[str, Any]], output_dir: Path, trials: int = 30
) -> pd.DataFrame:
    records: list[dict[str, object]] = []
    for scenario_index, item in enumerate(scenarios):
        metadata, curve = item["metadata"], item["curve"]
        variants: list[tuple[str, str, object, int]] = [
            ("sugd_scale", "normalized", SuGDTracker(), 1),
            (
                "sugd_scale",
                "legacy_raw",
                SuGDTracker(normalize_domain=False, normalize_objective=False),
                1,
            ),
            ("sugd_tolerance", "eta_1e-2", SuGDTracker(eta=1e-2), 1),
            ("sugd_tolerance", "eta_1e-3", SuGDTracker(eta=1e-3), 1),
            ("sugd_tolerance", "eta_1e-4", SuGDTracker(eta=1e-4), 1),
        ]
        for ablation, variant, tracker, repeats in variants:
            for trial in range(repeats):
                started = time.perf_counter()
                result = tracker.optimize(curve)
                elapsed = time.perf_counter() - started
                records.append(
                    _record_result(
                        "SuGD",
                        result,
                        curve,
                        metadata,
                        None,
                        trial,
                        elapsed,
                        ablation=ablation,
                        variant=variant,
                    )
                )
        for particles in (6, 12, 24):
            for trial in range(trials):
                tracker = PSOTracker(
                    particles=particles,
                    seed=BASE_SEED + scenario_index * 10_000 + particles * 100 + trial,
                )
                started = time.perf_counter()
                result = tracker.optimize(curve, spread_init=False)
                elapsed = time.perf_counter() - started
                records.append(
                    _record_result(
                        "PSO",
                        result,
                        curve,
                        metadata,
                        None,
                        trial,
                        elapsed,
                        ablation="pso_swarm_size",
                        variant=f"particles_{particles}",
                    )
                )
        for spread_init, variant in ((False, "random"), (True, "spread")):
            for trial in range(trials):
                tracker = PSOTracker(
                    seed=BASE_SEED + scenario_index * 10_000 + trial
                )
                started = time.perf_counter()
                result = tracker.optimize(curve, spread_init=spread_init)
                elapsed = time.perf_counter() - started
                records.append(
                    _record_result(
                        "PSO",
                        result,
                        curve,
                        metadata,
                        None,
                        trial,
                        elapsed,
                        ablation="pso_initialization",
                        variant=variant,
                    )
                )
        print(f"Processed ablation curves: {scenario_index + 1}/{len(scenarios)}")
    frame = pd.DataFrame.from_records(records)
    frame.to_csv(output_dir / "ablation_runs.csv", index=False)
    return frame


def _cluster_bootstrap_ci(
    frame: pd.DataFrame, metric: str, repetitions: int = 4000
) -> tuple[float, float]:
    per_scenario = frame.groupby("experiment_id", sort=True)[metric].mean().to_numpy()
    rng = np.random.default_rng(BASE_SEED)
    draws = rng.choice(per_scenario, size=(repetitions, per_scenario.size), replace=True)
    means = draws.mean(axis=1)
    return float(np.quantile(means, 0.025)), float(np.quantile(means, 0.975))


def summarize(primary: pd.DataFrame, ablations: pd.DataFrame, output_dir: Path) -> dict[str, Any]:
    grouped = primary.groupby(["snr_db", "algorithm"], sort=False)
    summaries = grouped.agg(
        runs=("success", "size"),
        success_rate_pct=("success", lambda values: 100.0 * values.mean()),
        mean_efficiency_pct=("efficiency_pct", "mean"),
        median_efficiency_pct=("efficiency_pct", "median"),
        efficiency_q1_pct=("efficiency_pct", lambda values: values.quantile(0.25)),
        efficiency_q3_pct=("efficiency_pct", lambda values: values.quantile(0.75)),
        median_convergence_iteration=("convergence_iteration", "median"),
        median_iterations=("iterations", "median"),
        median_fitness_evaluations=("fitness_evaluations", "median"),
        median_runtime_ms=("runtime_ms", "median"),
    ).reset_index()
    summaries.to_csv(output_dir / "summary_by_condition.csv", index=False)
    threshold_rows = []
    for (snr, algorithm), group in primary.groupby(["snr_db", "algorithm"], sort=False):
        for tolerance_pct in (0.1, 0.5, 1.0, 2.0, 5.0):
            threshold_rows.append(
                {
                    "snr_db": snr,
                    "algorithm": algorithm,
                    "terminal_relative_power_error_tolerance_pct": tolerance_pct,
                    "success_rate_pct": 100.0
                    * (group["relative_power_error_pct"] <= tolerance_pct).mean(),
                }
            )
    pd.DataFrame.from_records(threshold_rows).to_csv(
        output_dir / "success_threshold_sensitivity.csv", index=False
    )

    paired = primary.pivot(
        index=["experiment_id", "trial", "snr_db"],
        columns="algorithm",
        values="efficiency_pct",
    ).reset_index()
    differences: dict[str, dict[str, float]] = {}
    for snr in primary["snr_db"].unique():
        subset = paired[paired["snr_db"] == snr].copy()
        subset["sugd_minus_pso"] = subset["SuGD"] - subset["PSO"]
        ci = _cluster_bootstrap_ci(subset, "sugd_minus_pso")
        differences[str(snr)] = {
            "mean_efficiency_difference_pct_points": float(subset["sugd_minus_pso"].mean()),
            "cluster_bootstrap_95ci_low": ci[0],
            "cluster_bootstrap_95ci_high": ci[1],
        }

    if ablations.empty:
        ablation_summary = pd.DataFrame(
            columns=[
                "ablation",
                "variant",
                "algorithm",
                "runs",
                "success_rate_pct",
                "mean_efficiency_pct",
                "median_efficiency_pct",
                "median_iterations",
                "median_fitness_evaluations",
                "median_runtime_ms",
            ]
        )
    else:
        ablation_summary = (
            ablations.groupby(["ablation", "variant", "algorithm"], sort=False)
            .agg(
                runs=("success", "size"),
                success_rate_pct=("success", lambda values: 100.0 * values.mean()),
                mean_efficiency_pct=("efficiency_pct", "mean"),
                median_efficiency_pct=("efficiency_pct", "median"),
                median_iterations=("iterations", "median"),
                median_fitness_evaluations=("fitness_evaluations", "median"),
                median_runtime_ms=("runtime_ms", "median"),
            )
            .reset_index()
        )
        ablation_summary.to_csv(output_dir / "ablation_summary.csv", index=False)
    result: dict[str, Any] = {
        "scenario_count": int(primary["experiment_id"].nunique()),
        "trials_per_scenario_condition": int(primary["trial"].nunique()),
        "root_seed": BASE_SEED,
        "conditions": ["noise_free", "50dB", "40dB", "30dB"],
        "success_threshold_relative_error_pct": SUCCESS_TOLERANCE * 100.0,
        "primary_summary": summaries.to_dict(orient="records"),
        "paired_efficiency_difference": differences,
        "ablation_summary": ablation_summary.to_dict(orient="records"),
    }
    (output_dir / "summary.json").write_text(json.dumps(result, indent=2) + "\n")
    _plot_summary(summaries, output_dir / "tracking_summary.png")
    return result


def _plot_summary(summary: pd.DataFrame, path: Path) -> None:
    labels = ["noise_free", "50dB", "40dB", "30dB"]
    x = np.arange(len(labels))
    figure, axes = plt.subplots(1, 2, figsize=(10, 4))
    for algorithm, marker in (("PSO", "o"), ("SuGD", "s")):
        selected = summary[summary["algorithm"] == algorithm].set_index("snr_db")
        selected = selected.reindex(labels)
        axes[0].plot(
            x, selected["mean_efficiency_pct"], marker=marker, label=algorithm
        )
        axes[1].plot(
            x, selected["success_rate_pct"], marker=marker, label=algorithm
        )
    for axis, title, ylabel in (
        (axes[0], "Mean realized MPPT efficiency", "Efficiency (%)"),
        (axes[1], "Global-peak success", "Successful runs (%)"),
    ):
        axis.set_xticks(x, ["No noise", "50 dB", "40 dB", "30 dB"])
        axis.set_title(title)
        axis.set_ylabel(ylabel)
        axis.grid(True, alpha=0.3)
        axis.legend()
    figure.tight_layout()
    figure.savefig(path, dpi=180)
    plt.close(figure)


def run_study(
    input_path: Path, output_dir: Path, trials: int = 30, ablations: bool = True
) -> dict[str, Any]:
    output_dir.mkdir(parents=True, exist_ok=True)
    data = load_scenarios(input_path)
    scenarios = build_curves(data)
    primary = run_primary(scenarios, output_dir, trials)
    ablation_data = (
        run_ablations(scenarios, output_dir, trials)
        if ablations
        else pd.DataFrame(columns=["experiment_id", "success"])
    )
    primary_summary = summarize(primary, ablation_data, output_dir)
    balanced_dir = output_dir / "balanced"
    balanced_dir.mkdir(parents=True, exist_ok=True)
    balanced_scenarios = build_curves(
        generate_balanced_scenarios(seed=BALANCED_SEED)
    )
    balanced_primary = run_primary(balanced_scenarios, balanced_dir, trials)
    balanced_summary = summarize(
        balanced_primary,
        pd.DataFrame(columns=["experiment_id", "success"]),
        balanced_dir,
    )
    balanced_summary["balanced_seed"] = BALANCED_SEED
    (balanced_dir / "summary.json").write_text(
        json.dumps(balanced_summary, indent=2) + "\n"
    )
    primary_summary["balanced_scenario_count"] = len(balanced_scenarios)
    primary_summary["balanced_seed"] = BALANCED_SEED
    (output_dir / "summary.json").write_text(
        json.dumps(primary_summary, indent=2) + "\n"
    )
    return primary_summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input",
        type=Path,
        default=Path("old/pv_50_control_experiments.xlsx"),
        help="Path to the archived 50-scenario workbook.",
    )
    parser.add_argument("--output", type=Path, default=Path("results"))
    parser.add_argument("--trials", type=int, default=30)
    parser.add_argument("--skip-ablations", action="store_true")
    args = parser.parse_args()
    result = run_study(args.input, args.output, args.trials, not args.skip_ablations)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()

