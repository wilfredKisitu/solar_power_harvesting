import json

from mppt_study.experiments import generate_balanced_scenarios


def test_balanced_generator_has_ten_valid_cases_per_regime_and_is_reproducible():
    first = generate_balanced_scenarios(seed=77)
    second = generate_balanced_scenarios(seed=77)
    assert first.equals(second)
    assert first.groupby("scenario_type").size().to_dict() == {
        "Uniform_Baseline": 10,
        "Micro_shading_2_to_4_Cells": 10,
        "Gradient_Multi_Step": 10,
        "Alternating_Severe_Mismatch": 10,
        "Clustered_Noisy_Mismatch": 10,
    }
    for row in first.to_dict(orient="records"):
        sizes = json.loads(row["substring_sizes"])
        assert sum(sizes) == 54
        assert len([key for key in row if key.startswith("G_cell_")]) == 54
        assert len([key for key in row if key.startswith("T_cell_")]) == 54

