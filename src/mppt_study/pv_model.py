"""Single-diode PV module model with bypass-protected substrings."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.optimize import brentq


@dataclass(frozen=True)
class PVModuleConfig:
    """Reference module parameters inherited from the supplied notebook."""

    i_sc: float = 8.21
    v_oc: float = 32.9
    k_i: float = 0.0032
    n_s: int = 54
    n_p: int = 1
    r_s: float = 0.221
    r_sh: float = 415.405
    ideality: float = 1.3
    bandgap_ev: float = 1.1
    reference_temp_k: float = 298.15
    reference_irradiance: float = 1000.0

    def __post_init__(self) -> None:
        positive = (
            self.i_sc,
            self.v_oc,
            self.n_s,
            self.n_p,
            self.r_s,
            self.r_sh,
            self.ideality,
            self.reference_temp_k,
            self.reference_irradiance,
        )
        if any(value <= 0 for value in positive):
            raise ValueError("PV configuration values must be positive.")
        if self.k_i < 0 or self.bandgap_ev <= 0:
            raise ValueError("Temperature coefficient and bandgap are invalid.")


class PVSingleDiodeModel:
    """Numerically solve a one-diode model for series substrings and bypasses."""

    boltzmann = 1.380649e-23
    elementary_charge = 1.602176634e-19

    def __init__(self, config: PVModuleConfig | None = None) -> None:
        self.cfg = config or PVModuleConfig()
        vt_ref = self.boltzmann * self.cfg.reference_temp_k / self.elementary_charge
        thermal_voltage = self.cfg.n_s * self.cfg.ideality * vt_ref
        self.io_ref = self.cfg.i_sc / np.expm1(
            np.clip(self.cfg.v_oc / thermal_voltage, 0.0, 100.0)
        )

    def _parameters(
        self, irradiance: float, temp_k: float, n_s: int, n_p: int
    ) -> tuple[float, float, float, float, float]:
        if temp_k <= 0:
            raise ValueError("Cell temperature must be above absolute zero.")
        cfg = self.cfg
        iph_per_string = (
            cfg.i_sc + cfg.k_i * (temp_k - cfg.reference_temp_k)
        ) * max(irradiance, 0.0) / cfg.reference_irradiance
        vt = self.boltzmann * temp_k / self.elementary_charge
        io = self.io_ref * (temp_k / cfg.reference_temp_k) ** 3 * np.exp(
            np.clip(
                (self.elementary_charge * cfg.bandgap_ev / (cfg.ideality * self.boltzmann))
                * (1.0 / cfg.reference_temp_k - 1.0 / temp_k),
                -100.0,
                100.0,
            )
        )
        scale = (n_s / cfg.n_s) * (cfg.n_p / n_p)
        return iph_per_string, io, vt, cfg.r_s * scale, cfg.r_sh * scale

    def _residual(
        self,
        current: ArrayLike,
        voltage: ArrayLike,
        irradiance: float,
        temp_k: float,
        n_s: int,
        n_p: int,
    ) -> NDArray[np.float64]:
        iph, io, vt, rs, rsh = self._parameters(irradiance, temp_k, n_s, n_p)
        internal_voltage = np.asarray(voltage) + np.asarray(current) * rs
        argument = np.clip(
            internal_voltage / (n_s * self.cfg.ideality * vt), -100.0, 100.0
        )
        return np.asarray(
            n_p * iph - n_p * io * np.expm1(argument) - internal_voltage / rsh - current
        )

    def _isc(self, irradiance: float, temp_k: float, n_s: int, n_p: int) -> float:
        iph, _, _, _, _ = self._parameters(irradiance, temp_k, n_s, n_p)
        upper = max(n_p * iph * 1.25 + 1e-8, 1e-7)
        return float(
            brentq(
                lambda current: float(
                    self._residual(current, 0.0, irradiance, temp_k, n_s, n_p)
                ),
                0.0,
                upper,
            )
        )

    def _voc(self, irradiance: float, temp_k: float, n_s: int, n_p: int) -> float:
        upper = n_s * self.cfg.v_oc / self.cfg.n_s * 1.5
        while float(self._residual(0.0, upper, irradiance, temp_k, n_s, n_p)) > 0:
            upper *= 1.5
        return float(
            brentq(
                lambda voltage: float(
                    self._residual(0.0, voltage, irradiance, temp_k, n_s, n_p)
                ),
                0.0,
                upper,
            )
        )

    def _voltage_at_current(
        self,
        currents: NDArray[np.float64],
        irradiance: float,
        temp_k: float,
        n_s: int,
        n_p: int,
        voc: float,
    ) -> NDArray[np.float64]:
        """Vectorized bisection of the monotone diode equation."""
        low = np.zeros_like(currents)
        high = np.full_like(currents, voc)
        for _ in range(48):
            middle = (low + high) / 2.0
            residual = self._residual(
                currents, middle, irradiance, temp_k, n_s, n_p
            )
            above_root = residual > 0
            low = np.where(above_root, middle, low)
            high = np.where(above_root, high, middle)
        return (low + high) / 2.0

    def generate_partial_shading_curve(
        self,
        cell_irradiances: ArrayLike,
        cell_temperatures_c: ArrayLike,
        substring_sizes: list[int] | tuple[int, ...] | None = None,
        bypass_diode_drop: float = 0.7,
        num_points: int = 2500,
    ) -> dict[str, object]:
        """Return a sampled I-V/P-V curve for cell inputs grouped by bypass diode."""
        irradiances = np.asarray(cell_irradiances, dtype=float).ravel()
        temperatures = np.asarray(cell_temperatures_c, dtype=float).ravel()
        if irradiances.size != self.cfg.n_s or temperatures.size != self.cfg.n_s:
            raise ValueError(f"Expected {self.cfg.n_s} cell values for each input.")
        if not np.all(np.isfinite(irradiances)) or np.any(irradiances < 0):
            raise ValueError("Cell irradiance must be finite and non-negative.")
        if not np.all(np.isfinite(temperatures)):
            raise ValueError("Cell temperatures must be finite.")
        if bypass_diode_drop < 0 or num_points < 2:
            raise ValueError("Bypass drop must be non-negative and num_points >= 2.")

        if substring_sizes is None:
            if self.cfg.n_s % 3:
                raise ValueError("Specify substring sizes when cell count is not divisible by 3.")
            substring_sizes = [self.cfg.n_s // 3] * 3
        if any(int(size) != size for size in substring_sizes):
            raise ValueError("Substring sizes must be whole numbers of cells.")
        sizes = [int(size) for size in substring_sizes]
        if any(size <= 0 for size in sizes) or sum(sizes) != self.cfg.n_s:
            raise ValueError("Positive substring sizes must sum to the module cell count.")

        substrings: list[tuple[int, float, float, float, float]] = []
        start = 0
        for size in sizes:
            stop = start + size
            g = float(np.mean(irradiances[start:stop]))
            temp_k = float(np.mean(temperatures[start:stop]) + 273.15)
            isc = self._isc(g, temp_k, size, self.cfg.n_p)
            voc = self._voc(g, temp_k, size, self.cfg.n_p)
            substrings.append((size, g, temp_k, isc, voc))
            start = stop

        current_sweep = np.linspace(
            0.0, max(part[3] for part in substrings), num_points
        )
        total_voltage = np.zeros_like(current_sweep)
        for size, g, temp_k, isc, voc in substrings:
            below_isc = current_sweep < isc * (1.0 - 1e-10)
            at_isc = np.abs(current_sweep - isc) <= isc * 1e-10
            contribution = np.full_like(current_sweep, -bypass_diode_drop)
            contribution[at_isc] = 0.0
            contribution[below_isc] = self._voltage_at_current(
                current_sweep[below_isc], g, temp_k, size, self.cfg.n_p, voc
            )
            total_voltage += contribution

        crossing = np.flatnonzero(total_voltage <= 0.0)
        if crossing.size == 0:
            raise RuntimeError("Current sweep did not reach the array short-circuit point.")
        index = int(crossing[0])
        if index == 0:
            short_circuit_current = float(current_sweep[0])
        else:
            short_circuit_current = float(
                np.interp(
                    0.0,
                    [total_voltage[index], total_voltage[index - 1]],
                    [current_sweep[index], current_sweep[index - 1]],
                )
            )
        keep = current_sweep <= short_circuit_current
        voltage = np.concatenate(([0.0], total_voltage[keep][::-1]))
        current = np.concatenate(([short_circuit_current], current_sweep[keep][::-1]))
        order = np.argsort(voltage, kind="stable")
        voltage, current = voltage[order], current[order]
        voltage = np.maximum(voltage, 0.0)
        voltage, unique_indices = np.unique(voltage, return_index=True)
        current = current[unique_indices]
        if voltage.size < 2:
            raise ValueError("The array has no usable voltage range at this irradiance.")
        power = voltage * current
        mpp_index = int(np.argmax(power))
        return {
            "voltage": voltage,
            "current": current,
            "power": power,
            "mpp": (
                float(voltage[mpp_index]),
                float(current[mpp_index]),
                float(power[mpp_index]),
            ),
            "substrings": [
                {"cells": part[0], "irradiance": part[1], "isc": part[3], "voc": part[4]}
                for part in substrings
            ],
        }

