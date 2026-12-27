# Implementation trace

This is an execution and evidence log for reproducibility, not a transcript of
private reasoning.

## Source inspection

- Read the proposal PDF and both legacy notebooks; extracted the proposal's
  stated KD213GX-LP, double-diode, 30-repeat, and 30/40/50 dB noise scope.
- Inspected the archived configuration PDF: it is a control-system diagram and
  does not provide missing double-diode model parameters.
- Read the 50-case input workbook and existing result workbook. The input
  regimes contain one uniform, ten micro-shading, ten gradient, ten
  alternating-severe, and nineteen clustered/noisy cases.
- Confirmed the source mismatch: legacy notebook/workbook use a 54-cell
  single-diode module (`Isc=8.21 A`, `Voc=32.9 V`); the proposal requests a
  10-series-by-40-parallel KD213GX-LP array. The implementation therefore
  reports a reproducible legacy-model study and labels the proposal's
  unparameterized double-diode/array work as unvalidated.

## Changes made

- Moved the supplied notebooks, input/results workbooks, figures, PDFs, and
  notebook checkpoints into `old/` without deleting them.
- Added the installable `src/mppt_study/` package with a validated and
  vectorized substring PV curve solver; seeded scalar-voltage PSO and
  dimensionless SuGD trackers; paired AWGN sensor experiments; ablations; and
  a terminating balanced scenario generator.
- Added regression tests, an executable project configuration, updated
  reproduction instructions, and the methods/findings report in
  `implementation.tex`.
- The PV implementation reproduces the first saved input case at
  `25.40068145 V, 166.4134170 W`; the second case reproduces `82.315748 W`.
- Noise experiments retain commanded voltage as the optimization domain and
  perturb measured voltage/current used to form the noisy power objective.
  Final power is measured against the unperturbed curve at the chosen command
  voltage.

## Executed validation

- Installed project dependencies from `pyproject.toml` using `uv sync --extra test`.
- Ran `uv run --extra test pytest -q`; all 11 focused tests passed.
- Ran Python bytecode compilation and Pylance file syntax checks on the
  implementation and test modules.
- Ran the full command:

  ```text
  uv run mppt-study --input old/pv_50_control_experiments.xlsx --output results --trials 30
  ```

- The run outputs preserve case/trial-level evidence in
  `results/tracking_runs.csv` and `results/ablation_runs.csv`, with aggregate
  metrics and plots alongside them. The 50-case supplied set has 1500 runs per
  method/condition; a separate 50-case balanced supplement uses ten controls
  per regime and is stored in `results/balanced/`. The algorithm/noise root
  seed is `20261227`; balanced scenario generation uses seed `123`.
- Final output sizes: 12,000 supplied-cohort primary rows, 7,750 ablation
  rows, and 12,000 balanced-cohort primary rows. Recomputed MPP powers and
  voltages across all supplied cases differ from workbook ground truth by at
  most 4.84e-5 W and 4.97e-5 V, respectively,
  consistent with the workbook's four-decimal storage.

## Interpretation safeguards

- Runtime is measured Python execution for the tracker call only; it is not
  hardware timing or a microcontroller benchmark.
- The balanced cohort is synthetic and reported separately from the supplied
  workbook.
- A success is a final realized power within 1% of the sampled reference peak.
  A stagnation or iteration-cap exit remains visible in each result row.
- No claim is made for KD213GX-LP double-diode fidelity, a DC/DC converter,
  battery, dynamic weather, or field/hardware validation.

