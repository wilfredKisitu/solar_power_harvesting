"""Scalar-voltage PSO and SuGD optimizers."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray


def _validated_curve(curve: dict[str, object]) -> tuple[
    NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]
]:
    try:
        voltage = np.asarray(curve["voltage"], dtype=float).ravel()
        current = np.asarray(curve["current"], dtype=float).ravel()
        power = np.asarray(curve["power"], dtype=float).ravel()
    except KeyError as exc:
        raise ValueError(f"PV curve is missing {exc.args[0]!r}.") from exc
    if voltage.size != current.size or voltage.size != power.size:
        raise ValueError("Voltage, current, and power arrays must have equal length.")
    if voltage.size < 2:
        raise ValueError("At least two PV samples are required.")
    if not (
        np.all(np.isfinite(voltage))
        and np.all(np.isfinite(current))
        and np.all(np.isfinite(power))
    ):
        raise ValueError("PV curve contains non-finite values.")
    order = np.argsort(voltage, kind="stable")
    voltage, current, power = voltage[order], current[order], power[order]
    voltage, unique_indices = np.unique(voltage, return_index=True)
    current, power = current[unique_indices], power[unique_indices]
    if voltage.size < 2 or voltage[-1] <= voltage[0]:
        raise ValueError("PV curve must contain at least two unique voltages.")
    return voltage, current, power


@dataclass(frozen=True)
class PSOTracker:
    """Global-best PSO over a scalar PV operating-voltage interval."""

    particles: int = 12
    iterations: int = 35
    inertia_start: float = 0.7
    inertia_end: float = 0.2
    cognitive: float = 1.5
    social: float = 1.8
    velocity_fraction: float = 0.15
    seed: int = 42

    def __post_init__(self) -> None:
        if self.particles < 2 or self.iterations < 1:
            raise ValueError("PSO needs at least two particles and one iteration.")
        if not (0 <= self.inertia_end <= self.inertia_start):
            raise ValueError("Require 0 <= inertia_end <= inertia_start.")
        if self.cognitive < 0 or self.social < 0 or self.velocity_fraction <= 0:
            raise ValueError("PSO acceleration and velocity parameters are invalid.")

    def optimize(
        self, curve: dict[str, object], spread_init: bool = False
    ) -> dict[str, object]:
        voltage, current, power = _validated_curve(curve)
        lower, upper = float(voltage[0]), float(voltage[-1])
        span = upper - lower
        rng = np.random.default_rng(self.seed)
        if spread_init:
            positions = np.linspace(lower, upper, self.particles)
        else:
            positions = rng.uniform(lower, upper, self.particles)
        velocities = np.zeros(self.particles)
        pbest_positions = positions.copy()
        pbest_powers = np.full(self.particles, -np.inf)
        gbest_position = lower
        gbest_power = -np.inf
        history: dict[str, list[object]] = {
            "best_voltage": [],
            "best_power": [],
            "particle_voltage": [],
        }
        evaluations = 0

        for iteration in range(self.iterations):
            current_powers = np.interp(positions, voltage, power)
            evaluations += self.particles
            improved = current_powers > pbest_powers
            pbest_positions[improved] = positions[improved]
            pbest_powers[improved] = current_powers[improved]
            best_index = int(np.argmax(pbest_powers))
            if pbest_powers[best_index] > gbest_power:
                gbest_power = float(pbest_powers[best_index])
                gbest_position = float(pbest_positions[best_index])
            history["best_voltage"].append(gbest_position)
            history["best_power"].append(gbest_power)
            history["particle_voltage"].append(positions.copy())
            if iteration == self.iterations - 1:
                break

            inertia = (
                self.inertia_end
                if self.iterations == 1
                else self.inertia_start
                - (self.inertia_start - self.inertia_end)
                * iteration
                / (self.iterations - 1)
            )
            velocities = (
                inertia * velocities
                + self.cognitive * rng.random(self.particles) * (pbest_positions - positions)
                + self.social * rng.random(self.particles) * (gbest_position - positions)
            )
            velocities = np.clip(
                velocities, -self.velocity_fraction * span, self.velocity_fraction * span
            )
            proposed = positions + velocities
            positions = np.clip(proposed, lower, upper)
            velocities[positions != proposed] = 0.0

        tracked_current = float(np.interp(gbest_position, voltage, current))
        return {
            "v_gmpp": gbest_position,
            "i_gmpp": tracked_current,
            "p_gmpp": gbest_power,
            "iterations": self.iterations,
            "fitness_evaluations": evaluations,
            "history": history,
        }


@dataclass(frozen=True)
class SuGDTracker:
    """Bounded two-point SuGD with explicit dimensionless scaling by default."""

    alpha: float = 0.03
    eta: float = 1e-3
    max_iterations: int = 1000
    normalize_domain: bool = True
    normalize_objective: bool = True

    def __post_init__(self) -> None:
        if self.alpha <= 0 or self.eta <= 0 or self.max_iterations < 1:
            raise ValueError("SuGD step, tolerance, and iteration limit must be positive.")

    def optimize(self, curve: dict[str, object]) -> dict[str, object]:
        voltage, current, power = _validated_curve(curve)
        voltage_min, voltage_max = float(voltage[0]), float(voltage[-1])
        voltage_span = voltage_max - voltage_min
        if self.normalize_domain:
            lower, upper = 0.0, 1.0

            def to_voltage(x: float) -> float:
                return voltage_min + x * voltage_span

        else:
            lower, upper = voltage_min, voltage_max

            def to_voltage(x: float) -> float:
                return x

        power_scale = max(float(np.max(np.abs(power))), np.finfo(float).tiny)
        objective_scale = power_scale if self.normalize_objective else 1.0

        def objective(x: float) -> float:
            return -float(np.interp(to_voltage(x), voltage, power)) / objective_scale

        x1, x2 = lower, upper
        f1, f2 = objective(x1), objective(x2)
        evaluations = 2
        history: dict[str, list[float]] = {
            "x1": [x1],
            "x2": [x2],
            "best_voltage": [to_voltage(x1)],
            "stopping_metric": [],
        }

        def macro_gradient() -> float:
            distance = x1 - x2
            if abs(distance) <= 1e-14:
                return 0.0
            return (f1 - f2) / distance

        gradient = macro_gradient()

        def stopping_metric() -> float:
            return abs(x2 - x1) * (1.0 + abs(gradient))

        history["stopping_metric"].append(stopping_metric())
        iterations = 0
        stop_reason = "tolerance"
        while stopping_metric() > self.eta and iterations < self.max_iterations:
            previous = (x1, x2)
            if f2 - f1 < 0.0:
                x1 = float(np.clip(x1 - self.alpha * (x1 - x2) * (1.0 - gradient), lower, upper))
                f1 = objective(x1)
            else:
                x2 = float(np.clip(x2 - self.alpha * (x2 - x1) * (1.0 + gradient), lower, upper))
                f2 = objective(x2)
            evaluations += 1
            gradient = macro_gradient()
            iterations += 1
            history["x1"].append(x1)
            history["x2"].append(x2)
            history["best_voltage"].append(to_voltage(x1))
            history["stopping_metric"].append(stopping_metric())
            if previous == (x1, x2):
                stop_reason = "stagnation"
                break
        else:
            if iterations >= self.max_iterations and stopping_metric() > self.eta:
                stop_reason = "iteration_limit"

        tracked_voltage = to_voltage(x1)
        tracked_current = float(np.interp(tracked_voltage, voltage, current))
        tracked_power = float(np.interp(tracked_voltage, voltage, power))
        return {
            "v_gmpp": tracked_voltage,
            "i_gmpp": tracked_current,
            "p_gmpp": tracked_power,
            "iterations": iterations,
            "fitness_evaluations": evaluations,
            "stop_reason": stop_reason,
            "history": history,
        }

