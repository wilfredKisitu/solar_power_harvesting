# Maximum Power Point Tracking (MPPT) for Optimal Solar Power Harvesting

A physics-based photovoltaic (PV) simulation and optimization benchmark comparing **Particle Swarm Optimization (PSO)** against **Sub-Gradient Descent (SuGD)** for Maximum Power Point Tracking (MPPT) across 50 irradiance and partial-shading control scenarios.

## Overview

Non-uniform irradiance and partial shading introduce multiple local maxima on a solar PV array's power-voltage (P-V) curve, causing conventional gradient-based trackers to get trapped in suboptimal operating points. This repository models PV system behavior under varying environmental conditions and systematically benchmarks **PSO** and **SuGD** MPPT algorithms across **50 distinct control experiments** in terms of tracking accuracy, convergence behavior, and computational complexity.

## Repository Structure

```text
solar_power_harvesting/
├── pv_modeling.ipynb                               # Core PV system modeling, I-V/P-V curve generation, and MPPT setup
├── pv_modeling_two.ipynb                           # Extended multi-scenario simulations, benchmarking, and statistical analysis
├── pv_50_control_experiments.xlsx                  # Input configurations and environmental conditions for 50 test scenarios
├── pv_50_pso_vs_sugd_results.xlsx                  # Quantitative benchmark results comparing PSO vs. SuGD across all 50 scenarios
├── sample_configuration_file.pdf                   # Reference specification for PV array and simulation parameters
├── pv_modeling.png                                 # PV system model diagram / baseline I-V and P-V characteristics
├── particle_swarm_algorithm_implementation.png     # PSO MPPT architecture and workflow diagram
├── SuGD_algorithm.jpg                              # Sub-Gradient Descent (SuGD) MPPT workflow diagram
├── control_experiment.jpg                          # Control experiment setup overview
├── control_experiment_generation.jpg               # Synthetic/controlled shading scenario generation workflow
├── descriptive_analysis_50_experiments.png         # Statistical distribution of parameters across the 50 control scenarios
├── pso_vs_sugd_50_scenarios_comparison.png         # Comparative performance summary of PSO vs. SuGD
├── pso_vs_sugd_50_scenarios_comparison_4x1.png     # Multi-metric 4-panel performance comparison across 50 scenarios
├── complexity_evaluation_algorithm.png             # Computational complexity and runtime evaluation plot
└── README.md
```

## Key Features & Methodology

* **Physics-Based PV Array Modeling:** Simulates current-voltage ($I\text{-}V$) and power-voltage ($P\text{-}V$) curves under uniform irradiance and partial shading conditions ([`pv_modeling.ipynb`](pv_modeling.ipynb)).
* **Metaheuristic vs. Gradient MPPT Benchmarking:** Evaluates global search performance of **Particle Swarm Optimization (PSO)** against **Sub-Gradient Descent (SuGD)** for tracking the Global Maximum Power Point (GMPP).
* **50-Scenario Control Suite:** Tests algorithm robustness across 50 standardized experimental configurations ([`pv_50_control_experiments.xlsx`](pv_50_control_experiments.xlsx)) with full descriptive statistical profiling.
* **Complexity & Convergence Evaluation:** Analyzes both power harvesting efficiency and algorithmic computational overhead ([`complexity_evaluation_algorithm.png`](complexity_evaluation_algorithm.png)).

## Visual Results & Architecture

### PV Modeling & MPPT Algorithms

| PV System Model | Particle Swarm Optimization (PSO) | Sub-Gradient Descent (SuGD) |
| :---: | :---: | :---: |
| ![PV Modeling](pv_modeling.png) | ![PSO Implementation](particle_swarm_algorithm_implementation.png) | ![SuGD Algorithm](SuGD_algorithm.jpg) |

### 50-Scenario Benchmark Comparison
![PSO vs SuGD 50 Scenarios Comparison](pso_vs_sugd_50_scenarios_comparison_4x1.png)

## Installation

1. **Clone the repository:**
   ```bash
   git clone https://github.com
   cd solar_power_harvesting
   ```

2. **Create a virtual environment and install dependencies:**
   ```bash
   python -m venv venv
   source venv/bin/activate  # On Windows use: venv\Scripts\activate
   pip install numpy scipy pandas matplotlib openpyxl jupyter
   ```

## Usage

1. **Review System Parameters:** Open [`sample_configuration_file.pdf`](sample_configuration_file.pdf) and [`pv_50_control_experiments.xlsx`](pv_50_control_experiments.xlsx) to inspect the PV electrical parameters and scenario definitions.
2. **Run Core PV & MPPT Simulations:** Launch Jupyter and execute [`pv_modeling.ipynb`](pv_modeling.ipynb) to generate baseline $I\text{-}V$ / $P\text{-}V$ curves and test individual MPPT runs.
3. **Run the 50-Scenario Benchmark:** Execute [`pv_modeling_two.ipynb`](pv_modeling_two.ipynb) to reproduce the full PSO vs. SuGD comparative evaluation, descriptive statistics, and complexity plots.