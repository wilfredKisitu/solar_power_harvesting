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

## Proposal-scale extension and follow-up

- The proposal reports STC points for a KD213GX-LP-scale module and a 10s40p
  array, but no verified public target-module double-diode coefficient set or
  measured I--V curve was found. The nearby Kyocera KD215GX-LPU datasheet
  (`https://www.enfsolar.com/Product/pdf/Crystalline/5163b2eabaa26.pdf`)
  supplies only a clearly labeled \(I_{sc}\) temperature-coefficient proxy;
  it is not evidence for KD213GX-LP.
- Added `src/mppt_study/proposal_model.py`: fit four positive double-diode
  equivalent-module parameters to the proposal's four STC constraints, with
  \(n_1=0.98117\), \(n_2=2\), and nominal \(R_{sh}=415.405\,\Omega\) explicit.
  The model resolves 54 cell voltages, uses the legacy assumed three
  18-cell/0.7 V bypass layout, and scales identical modules/strings to 10s40p.
  It does not claim unique manufacturer parameters.
- Added `src/mppt_study/proposal_study.py` and the
  `mppt-proposal-study` command. It runs the balanced synthetic 50-case
  proposal-scale cohort (30 trials), Rsh sensitivity, 2500/5000/10000-point
  curve-grid convergence, and a five-regime dynamic actuator proxy. The proxy
  uses a full model-generated noisy P--V curve at each environmental
  transition; this is not sensor-only online MPPT or hardware-in-the-loop.
- Updated `implementation.tex` and `README.md` to distinguish the archived
  legacy benchmark from calibrated proposal-scale simulations and to classify
  remaining limitations. The report now reports success-threshold sensitivity
  instead of treating the 1% criterion as universal.
- After changing the proposal fit to use the stated \(n_1=0.98117\) and
  recording the temperature-coefficient provenance, `uv run --extra test
  pytest -q` passed all 15 tests. `git diff --check` also passed.
- The corrected full proposal-scale run completed with:

  ```text
  uv run mppt-proposal-study --output results/proposal_model --trials 30
  ```

- It produced 12,000 primary rows, 150 Rsh-sensitivity rows, 150 grid-
  convergence rows, and 300 dynamic actuator-proxy rows. The STC fit residual
  was below \(1.2\times10^{-15}\) after normalization; the largest absolute
  2500-vs-10000-point MPP differences across 50 scenarios were 0.00374% in
  power and 0.7161 V in voltage. Across 150 proxy runs per optimizer, mean
  integrated energy efficiency was 97.98% for PSO and 93.65% for SuGD, under
  the stated curve-oracle and actuator assumptions.
- The calibrated proposal-model 1%-success rates for PSO/SuGD were 99.93%/
  100% noise-free, 99.87%/97.67% at 50 dB, 96.73%/84.13% at 40 dB, and
  74.40%/47.93% at 30 dB. The lower SuGD mean efficiency at noisy conditions
  is retained as a result rather than masked by its comparatively high
  median.
- Existing legacy tracking outputs were not rerun; threshold-sensitivity CSVs
  were derived from their saved case-level records. The proposal run also
  writes its own threshold-sensitivity CSV and aggregate JSON.
- No output from the earlier stopped run is used. Remaining empirical
  limitations are exact target-module parameter identification, measured
  module/string mismatch and bypass behavior, a sensor-only online MPPT and
  circuit-level converter model, and physical or field validation.

## MATLAB and Python integration assessment

- Investigated the official [MATLAB Engine API for Python](https://www.mathworks.com/help/matlab/matlab_external/install-the-matlab-engine-for-python.html).
  It enables Python to call an installed MATLAB session; it is not itself a
  standalone MATLAB runtime or PV model.
- Checked the local environment: `command -v matlab` and
  `command -v simulink` returned no executable; the active project's Python
  environment reports neither `matlab` nor `matlabengine` importable. No
  Engine or Simulink experiment could therefore be run, and no MATLAB
  dependency or untested adapter was added.
- Reviewed MathWorks' [Solar Cell Parameter Extraction example](https://www.mathworks.com/help/simscape-electrical/ug/solar-cell-parameter-extraction-from-data.html).
  It fits a Solar Cell block to measured I--V data, so it may assist after
  obtaining an exact KD213GX-LP curve; it cannot supply the absent curve or
  identify the assumed double-diode parameterization from sparse STC points.
- Reviewed the [Simscape Electrical PV/boost-converter example](https://www.mathworks.com/help/simscape-electrical/ug/solar-pv-system-maximum-power-point-tracking-using-boost-converter.html).
  It offers a route to circuit-level simulation when the required products
  and parameters are available, but its reduced solar plant assumes uniform
  irradiance and temperature across panels. It would need modification for
  the cell-/module-mismatch experiments and would still not replace physical
  validation.
- Updated `implementation.tex` and `README.md` with the API setup concept,
  feature suitability, sources, current availability check, and explicit
  non-use. No MATLAB-derived results are mixed into the reported experiments.

