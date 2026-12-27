"""Proposal-scale, datasheet-calibrated double-diode model.

The diode and resistance parameters are estimates calibrated to the proposal's
four STC points. They are not manufacturer-published model coefficients.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.optimize import least_squares


@dataclass(frozen=True)
class KD213GXLPSTC:
    """STC points transcribed from the proposal's module parameter table."""

    p_mp_w: float = 213.15
    v_mp_v: float = 29.0
    i_mp_a: float = 7.35
    v_oc_v: float = 36.3
    i_sc_a: float = 7.84
    cells_in_series: int = 54
    modules_in_series: int = 10
    strings_in_parallel: int = 40
    ideality: float = 0.98117

    def __post_init__(self) -> None:
        if min(
            self.p_mp_w,
            self.v_mp_v,
            self.i_mp_a,
            self.v_oc_v,
            self.i_sc_a,
            self.cells_in_series,
            self.modules_in_series,
            self.strings_in_parallel,
            self.ideality,
        ) <= 0:
            raise ValueError("STC electrical parameters must be positive.")
        if not np.isclose(self.p_mp_w, self.v_mp_v * self.i_mp_a, rtol=2e-3):
            raise ValueError("Pmp must agree with Vmp times Imp within datasheet rounding.")


@dataclass(frozen=True)
class DoubleDiodeFit:
    """Estimated STC equivalent-module parameters, in SI units."""

    photocurrent_a: float
    saturation_current_1_a: float
    saturation_current_2_a: float
    series_resistance_ohm: float
    shunt_resistance_ohm: float
    ideality_1: float
    ideality_2: float
    normalized_fit_residuals: tuple[float, ...]


def fit_double_diode_stc(
    specs: KD213GXLPSTC | None = None,
    shunt_resistance_ohm: float = 415.405,
    ideality_1: float | None = None,
    ideality_2: float = 2.0,
) -> DoubleDiodeFit:
    """Fit a double-diode curve to STC points under fixed shape assumptions.

    Four unknown positive parameters are fitted to Isc, Voc, Vmp/Imp, and the
    stationarity condition dP/dV=0 at MPP. Rsh, diode idealities, cell count,
    and the ratio of idealities are set by assumptions; results therefore have
    an explicit Rsh sensitivity analysis rather than claiming unique physics.
    """
    stc = specs or KD213GXLPSTC()
    ideality_1 = stc.ideality if ideality_1 is None else ideality_1
    if shunt_resistance_ohm <= 0 or ideality_1 <= 0 or ideality_2 <= 0:
        raise ValueError("Shunt resistance and diode idealities must be positive.")
    temperature_k = 298.15
    vt = 1.380649e-23 * temperature_k / 1.602176634e-19
    a1 = ideality_1 * stc.cells_in_series * vt
    a2 = ideality_2 * stc.cells_in_series * vt

    def current_residual(parameters: NDArray[np.float64], voltage: float, current: float) -> tuple[float, float]:
        iph, io1, io2, rs = np.exp(parameters)
        diode_voltage = voltage + current * rs
        exponent_1 = np.clip(diode_voltage / a1, -100.0, 100.0)
        exponent_2 = np.clip(diode_voltage / a2, -100.0, 100.0)
        exp_1, exp_2 = np.exp(exponent_1), np.exp(exponent_2)
        residual = (
            iph
            - io1 * np.expm1(exponent_1)
            - io2 * np.expm1(exponent_2)
            - diode_voltage / shunt_resistance_ohm
            - current
        )
        derivative_voltage = -(io1 * exp_1 / a1 + io2 * exp_2 / a2 + 1.0 / shunt_resistance_ohm)
        derivative_current = -(
            io1 * exp_1 * rs / a1
            + io2 * exp_2 * rs / a2
            + rs / shunt_resistance_ohm
            + 1.0
        )
        return float(residual), float(-derivative_voltage / derivative_current)

    def equations(parameters: NDArray[np.float64]) -> NDArray[np.float64]:
        isc_residual, _ = current_residual(parameters, 0.0, stc.i_sc_a)
        voc_residual, _ = current_residual(parameters, stc.v_oc_v, 0.0)
        mpp_residual, dpower_dvoltage = current_residual(
            parameters, stc.v_mp_v, stc.i_mp_a
        )
        return np.asarray(
            [
                isc_residual / stc.i_sc_a,
                voc_residual / stc.i_sc_a,
                mpp_residual / stc.i_sc_a,
                (stc.i_mp_a + stc.v_mp_v * dpower_dvoltage) / stc.i_sc_a,
            ]
        )

    initial = np.log([stc.i_sc_a, 3e-11, 1e-6, 0.4])
    lower = np.log([stc.i_sc_a * 0.8, 1e-16, 1e-16, 1e-4])
    upper = np.log([stc.i_sc_a * 1.2, 1e-4, 1e-4, 5.0])
    fit = least_squares(
        equations,
        initial,
        bounds=(lower, upper),
        max_nfev=10000,
        xtol=1e-13,
        ftol=1e-13,
        gtol=1e-13,
    )
    residuals = equations(fit.x)
    if not fit.success or np.max(np.abs(residuals)) > 1e-6:
        raise RuntimeError(
            f"STC double-diode fit failed to meet constraints: {residuals.tolist()}"
        )
    iph, io1, io2, rs = np.exp(fit.x)
    return DoubleDiodeFit(
        photocurrent_a=float(iph),
        saturation_current_1_a=float(io1),
        saturation_current_2_a=float(io2),
        series_resistance_ohm=float(rs),
        shunt_resistance_ohm=shunt_resistance_ohm,
        ideality_1=ideality_1,
        ideality_2=ideality_2,
        normalized_fit_residuals=tuple(float(value) for value in residuals),
    )


class ProposalArrayModel:
    """Cell-resolved 54-cell module model and ideal 10s40p array scale-up."""

    boltzmann = 1.380649e-23
    elementary_charge = 1.602176634e-19
    bandgap_ev = 1.1
    reference_temp_k = 298.15
    reference_irradiance = 1000.0

    def __init__(
        self,
        fit: DoubleDiodeFit | None = None,
        specs: KD213GXLPSTC | None = None,
        substring_sizes: tuple[int, ...] = (18, 18, 18),
        bypass_diode_drop_v: float = 0.7,
        isc_temp_coefficient_a_per_k: float = 0.00527,
    ) -> None:
        self.specs = specs or KD213GXLPSTC()
        self.fit = fit or fit_double_diode_stc(self.specs)
        self.substring_sizes = tuple(int(size) for size in substring_sizes)
        if (
            any(size <= 0 for size in self.substring_sizes)
            or sum(self.substring_sizes) != self.specs.cells_in_series
        ):
            raise ValueError("Substring sizes must sum to the module cell count.")
        if bypass_diode_drop_v < 0:
            raise ValueError("Bypass-diode drop must be non-negative.")
        self.bypass_diode_drop_v = bypass_diode_drop_v
        self.isc_temp_coefficient_a_per_k = isc_temp_coefficient_a_per_k

    def _cell_current_residual(
        self,
        current: NDArray[np.float64],
        voltage: NDArray[np.float64],
        irradiance: NDArray[np.float64],
        temp_k: NDArray[np.float64],
    ) -> NDArray[np.float64]:
        fit = self.fit
        stc = self.specs
        iph = (
            fit.photocurrent_a
            + self.isc_temp_coefficient_a_per_k * (temp_k - self.reference_temp_k)
        ) * np.maximum(irradiance, 0.0) / self.reference_irradiance
        vt = self.boltzmann * temp_k / self.elementary_charge
        io_1 = fit.saturation_current_1_a * (temp_k / self.reference_temp_k) ** 3 * np.exp(
            np.clip(
                self.elementary_charge
                * self.bandgap_ev
                / (fit.ideality_1 * self.boltzmann)
                * (1.0 / self.reference_temp_k - 1.0 / temp_k),
                -100.0,
                100.0,
            )
        )
        io_2 = fit.saturation_current_2_a * (temp_k / self.reference_temp_k) ** 3 * np.exp(
            np.clip(
                self.elementary_charge
                * self.bandgap_ev
                / (fit.ideality_2 * self.boltzmann)
                * (1.0 / self.reference_temp_k - 1.0 / temp_k),
                -100.0,
                100.0,
            )
        )
        rs_cell = fit.series_resistance_ohm / stc.cells_in_series
        rsh_cell = fit.shunt_resistance_ohm / stc.cells_in_series
        diode_voltage = voltage + current * rs_cell
        exponent_1 = np.clip(diode_voltage / (fit.ideality_1 * vt), -100.0, 100.0)
        exponent_2 = np.clip(diode_voltage / (fit.ideality_2 * vt), -100.0, 100.0)
        return (
            iph
            - io_1 * np.expm1(exponent_1)
            - io_2 * np.expm1(exponent_2)
            - diode_voltage / rsh_cell
            - current
        )

    def generate_array_curve(
        self,
        cell_irradiances: ArrayLike,
        cell_temperatures_c: ArrayLike,
        num_points: int = 2500,
    ) -> dict[str, object]:
        """Build a string curve with cell-level mismatch and substring bypass.

        All modules are assigned the same cell profile and all strings are
        identical. The specified 10-series, 40-parallel configuration scales
        the module curve without modeling string-to-string mismatch.
        """
        irradiance = np.asarray(cell_irradiances, dtype=float).ravel()
        temperature_c = np.asarray(cell_temperatures_c, dtype=float).ravel()
        if irradiance.size != self.specs.cells_in_series or temperature_c.size != irradiance.size:
            raise ValueError(f"Expected {self.specs.cells_in_series} cell values per module.")
        if (
            not np.all(np.isfinite(irradiance))
            or np.any(irradiance < 0)
            or not np.all(np.isfinite(temperature_c))
            or np.any(temperature_c <= -273.15)
        ):
            raise ValueError("Cell irradiance and temperature inputs are not physical.")
        if num_points < 2:
            raise ValueError("At least two current samples are required.")

        temp_k = (temperature_c + 273.15)[None, :]
        g = irradiance[None, :]
        iph = (
            self.fit.photocurrent_a
            + self.isc_temp_coefficient_a_per_k * (temp_k - self.reference_temp_k)
        ) * np.maximum(g, 0.0) / self.reference_irradiance
        max_current = max(float(np.max(iph)), 1e-9)
        string_current = np.linspace(0.0, max_current, num_points)
        cell_currents = string_current[:, None]
        low = np.full((1, irradiance.size), -5.0)
        high = np.full((1, irradiance.size), 1.2)
        for _ in range(52):
            middle = (low + high) / 2.0
            residual = self._cell_current_residual(cell_currents, middle, g, temp_k)
            low = np.where(residual > 0.0, middle, low)
            high = np.where(residual > 0.0, high, middle)
        cell_voltage = (low + high) / 2.0

        substring_voltage = np.zeros_like(string_current)
        start = 0
        for size in self.substring_sizes:
            stop = start + size
            substring_voltage += np.maximum(
                np.sum(cell_voltage[:, start:stop], axis=1),
                -self.bypass_diode_drop_v,
            )
            start = stop

        crossing = np.flatnonzero(substring_voltage <= 0.0)
        if crossing.size == 0:
            raise RuntimeError("The current sweep did not reach zero array voltage.")
        index = int(crossing[0])
        if index == 0:
            isc = 0.0
        else:
            isc = float(
                np.interp(
                    0.0,
                    [substring_voltage[index], substring_voltage[index - 1]],
                    [string_current[index], string_current[index - 1]],
                )
            )
        valid = string_current <= isc
        module_voltage = np.concatenate(([0.0], substring_voltage[valid][::-1]))
        module_current = np.concatenate(([isc], string_current[valid][::-1]))
        order = np.argsort(module_voltage, kind="stable")
        module_voltage, module_current = module_voltage[order], module_current[order]
        module_voltage, unique = np.unique(module_voltage, return_index=True)
        module_current = module_current[unique]
        if module_voltage.size < 2:
            raise ValueError("The modeled module has no usable voltage range.")

        array_voltage = module_voltage * self.specs.modules_in_series
        array_current = module_current * self.specs.strings_in_parallel
        power = array_voltage * array_current
        mpp_index = int(np.argmax(power))
        return {
            "voltage": array_voltage,
            "current": array_current,
            "power": power,
            "mpp": (
                float(array_voltage[mpp_index]),
                float(array_current[mpp_index]),
                float(power[mpp_index]),
            ),
            "module_mpp": (
                float(array_voltage[mpp_index] / self.specs.modules_in_series),
                float(array_current[mpp_index] / self.specs.strings_in_parallel),
                float(power[mpp_index] / (
                    self.specs.modules_in_series * self.specs.strings_in_parallel
                )),
            ),
        }

