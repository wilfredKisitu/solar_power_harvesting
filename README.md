# Reproducible PV MPPT Study

This repository contains a clean Python reimplementation of the supplied
SuGD/PSO MPPT experiment, with the original notebooks, input workbooks, figures,
and PDFs preserved in [`old/`](old/).

## Study layout

```text
implementation.tex          Methods, experiments, results, and limitations
agentic_trace.md            Reproducibility and execution log
src/mppt_study/              PV model, trackers, benchmark, and ablations
tests/                       Focused regression tests
results/                     Run-level CSVs, summaries, and comparison figure
old/                          Supplied notebooks, data, diagrams, and PDFs
```

The legacy benchmark preserves the 50-case workbook and 54-cell single-diode
model in [`pv_modeling_two.ipynb`](old/pv_modeling_two.ipynb). In response to
the proposal/model mismatch, the package also includes a proposal-scale
54-cell double-diode model calibrated to the proposal's STC points and
configured as a 10-series-by-40-parallel array. Its diode, resistance, and
temperature parameters are explicit estimates with sensitivity analyses,
not manufacturer-published KD213GX-LP coefficients. An idealized dynamic
actuator proxy tests time-varying irradiance and response, but it does not
constitute controller hardware validation. See
[`implementation.tex`](implementation.tex) for measured outputs and remaining
assumptions.

## Optional MATLAB integration

MathWorks provides the [MATLAB Engine API for Python](https://www.mathworks.com/help/matlab/matlab_external/install-the-matlab-engine-for-python.html),
which lets Python call functions in an installed MATLAB session with
`import matlab.engine; matlab.engine.start_matlab()`. It is not a standalone
Python PV solver: it requires an accessible MATLAB installation and its Engine
API installed for the selected Python interpreter.

This workspace has no `matlab` or `simulink` executable and no `matlab` /
`matlabengine` Python module, so this study does not claim MATLAB-derived
results. MathWorks' [Solar Cell Parameter Extraction example](https://www.mathworks.com/help/simscape-electrical/ug/solar-cell-parameter-extraction-from-data.html)
uses measured I--V data to fit a Solar Cell block; it cannot resolve the
missing KD213GX-LP measurements from the proposal's sparse STC points. The
[PV/boost-converter example](https://www.mathworks.com/help/simscape-electrical/ug/solar-pv-system-maximum-power-point-tracking-using-boost-converter.html)
could support circuit-level dynamic tests, but its reduced plant assumes
uniform irradiance and temperature across panels. Exact module curves,
shading data, and an installed MATLAB/Simulink/Simscape environment would
still be needed for those follow-up tests.

## Reproduce

Requires Python 3.10 or later and `uv`.

```bash
uv sync --extra test
uv run pytest
uv run mppt-study --input old/pv_50_control_experiments.xlsx --output results --trials 30
uv run mppt-proposal-study --output results/proposal_model --trials 30
```

The benchmark runs the 50 supplied cell-level cases with 30 repeats per
algorithm and condition: noise-free, and AWGN sensor perturbations at 50, 40,
and 30 dB. It also executes SuGD scaling/tolerance ablations and PSO swarm-size
and initialization ablations. Because the supplied workbook contains only
one uniform case, the command also generates a balanced 50-case supplement
(10 per regime) and runs the same primary conditions on it. The full run is
deterministic from the documented seeds, except for measured wall-clock runtime.

Generated files:

* `results/tracking_runs.csv` — each algorithm/scenario/trial/condition result.
* `results/ablation_runs.csv` — each ablation result.
* `results/summary_by_condition.csv` and `results/ablation_summary.csv` —
  aggregate metrics.
* `results/success_threshold_sensitivity.csv` — success rates at 0.1%, 0.5%,
  1%, 2%, and 5% terminal-power tolerances.
* `results/summary.json` — run counts and cluster-bootstrap intervals.
* `results/tracking_summary.png` — efficiency and success-rate plot.
* `results/balanced/` — equivalent outputs for the balanced supplementary set.
* `results/proposal_model/` — proposal-scale double-diode, Rsh and grid
  sensitivity, threshold-sensitivity, noisy runs, and dynamic actuator-proxy
  results. The proxy uses a model-curve oracle and assumed actuator constants;
  it is not a hardware validation.

To omit the additional ablations, use `--skip-ablations`. The command still
produces the primary benchmark results and summaries.
