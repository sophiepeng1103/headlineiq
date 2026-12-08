"""Reproduce every saved scenario and grid without changing team assets."""
import json
from pathlib import Path

import numpy as np

from decision_support import MODELS, run_replay, saved_results, threshold_grid, validation_splits
from prototype import available_live_models

COLUMNS = [
    "mean_clicks", "clicks_per_1000", "click_regret", "best_headline_rate",
    "mean_test_impressions", "publish_share", "short_test_share", "full_test_share",
]


def verify():
    tables = saved_results()
    scenario_errors = {}
    for row in tables["scenarios"].itertuples(index=False):
        actual = run_replay(row.traffic, row.short, row.full, row.gap_scale, row.confidence_scale)["summary"].set_index(["model", "policy"]).sort_index()
        expected = tables["policy_results"].query("scenario == @row.name").set_index(["model", "policy"]).sort_index()
        error = float(np.max(np.abs(actual[COLUMNS].to_numpy() - expected[COLUMNS].to_numpy())))
        np.testing.assert_allclose(actual[COLUMNS], expected[COLUMNS], rtol=1e-11, atol=1e-10)
        scenario_errors[row.name] = error
    grid_errors = {}
    for model in MODELS:
        cols = ["mean_clicks", "publish_share", "short_test_share", "full_test_share"]
        actual = threshold_grid(model).set_index(["short_from", "publish_from"]).sort_index()
        expected = tables["threshold_search"].query("model == @model").set_index(["short_from", "publish_from"]).sort_index()
        np.testing.assert_allclose(actual[cols], expected[cols], rtol=1e-11, atol=1e-10)
        grid_errors[model] = float(np.max(np.abs(actual[cols].to_numpy() - expected[cols].to_numpy())))
    tune, heldout = validation_splits()
    assert not set(tune.story_cluster) & set(heldout.story_cluster)
    return {
        "scenario_max_absolute_errors": scenario_errors,
        "threshold_grid_max_absolute_errors": grid_errors,
        "tuning_pairs": len(tune), "tuning_stories": tune.story_cluster.nunique(),
        "evaluation_pairs": len(heldout), "evaluation_groups": heldout.group_id.nunique(),
        "evaluation_stories": heldout.story_cluster.nunique(),
        "live_models_available": available_live_models(),
        "distilbert_live_verified": False,
        "rules": tables["chosen_rules"].to_dict(orient="records"),
        "main_results": run_replay()["summary"].to_dict(orient="records"),
    }


if __name__ == "__main__":
    output = verify()
    path = Path(__file__).resolve().parent / "verification.json"
    path.write_text(json.dumps(output, indent=2, default=int) + "\n")
    print(f"PASS: all 8 scenarios / both models / 4 policies; both tuning grids. Written {path.name}")
