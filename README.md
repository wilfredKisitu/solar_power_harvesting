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

The study is based on the 50-case workbook and the 54-cell single-diode model
in the supplied [`pv_modeling_two.ipynb`](old/pv_modeling_two.ipynb). The
proposal PDF asks for a KD213GX-LP double-diode array and other conditions
whose required electrical and circuit parameters are not fully supplied.
Accordingly, the reimplementation does not present those unavailable
double-diode or converter results as measured facts; see
[`implementation.tex`](implementation.tex) for scope and limitations.

## Reproduce

Requires Python 3.10 or later and `uv`.

```bash
uv sync --extra test
uv run pytest
uv run mppt-study --input old/pv_50_control_experiments.xlsx --output results --trials 30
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
* `results/summary.json` — run counts and cluster-bootstrap intervals.
* `results/tracking_summary.png` — efficiency and success-rate plot.
* `results/balanced/` — equivalent outputs for the balanced supplementary set.

To omit the additional ablations, use `--skip-ablations`. The command still
produces the primary benchmark results and summaries.
