"""Boundary and report-reproduction checks for decision-critical behavior."""
import hashlib
import json
from pathlib import Path

import numpy as np
import pytest

from decision_support import heldout_cases, recommendation, run_replay, saved_results, team_modules
from prototype import REPO_ROOT


@pytest.mark.parametrize("p,action", [
    (0.5, "full_test"), (0.54999, "full_test"), (0.55, "short_test"),
    (0.69999, "short_test"), (0.7, "publish"), (0.4, "short_test"),
    (0.2, "publish"),
])
def test_rule_uses_preferred_headline_and_correct_boundary(p, action):
    assert recommendation(p, "distilbert")["action"] == action


def test_custom_replay_reproduces_all_saved_scenarios():
    tables = saved_results()
    columns = ["mean_clicks", "clicks_per_1000", "click_regret", "best_headline_rate", "mean_test_impressions", "publish_share", "short_test_share", "full_test_share"]
    for _, scenario in tables["scenarios"].iterrows():
        replayed = run_replay(int(scenario.traffic), int(scenario.short), int(scenario.full), scenario.gap_scale, scenario.confidence_scale)["summary"].set_index(["model", "policy"]).sort_index()
        expected = tables["policy_results"].loc[tables["policy_results"].scenario.eq(scenario["name"])].set_index(["model", "policy"]).sort_index()
        np.testing.assert_allclose(replayed[columns], expected[columns], rtol=1e-11, atol=1e-10)


def test_historical_examples_are_only_reserved_validation_stories():
    inputs, _ = team_modules()
    data = inputs.load_data(("distilbert", "tfidf_ridge"), "val")
    tune, evaluation = inputs.split_validation(data, 242)
    cases = heldout_cases()
    assert set(cases.split) == {"val"}
    assert not set(tune.story_cluster) & set(cases.story_cluster)
    assert len(cases) == len(evaluation) == 5325
    assert cases.pair_id.is_unique


def test_downloaded_team_assets_remain_unchanged():
    for name in ("SOURCE.json", "DECISION_SOURCE.json"):
        manifest = json.loads((Path(__file__).resolve().parents[1] / "provenance" / name).read_text())
        for entry in manifest["files"]:
            assert hashlib.sha256((REPO_ROOT / entry["path"]).read_bytes()).hexdigest() == entry["sha256"]


@pytest.mark.parametrize("params,message", [
    ((10000, 1001, 4000, 1, 1), "even"),
    ((4000, 1000, 4000, 1, 1), "short test < longer test"),
    ((10000, 1000, 4000, -1, 1), "CTR-gap"),
    ((10000, 1000, 4000, 1, 1.1), "Confidence"),
    ((10000, 1000.5, 4000, 1, 1), "whole"),
])
def test_scenario_validation(params, message):
    from decision_support import validate_scenario
    with pytest.raises(ValueError, match=message):
        validate_scenario(*params)


def test_tuning_heatmap_reproduces_saved_grid_and_keeps_stories_separate():
    from decision_support import threshold_grid, validation_splits, tuning_replay
    tune, evaluation = validation_splits()
    data, _, _, _ = tuning_replay()
    assert set(data.story_cluster) == set(tune.story_cluster)
    assert not set(data.story_cluster) & set(evaluation.story_cluster)
    for model in ("distilbert", "tfidf_ridge"):
        actual = threshold_grid(model).set_index(["short_from", "publish_from"]).sort_index()
        expected = saved_results()["threshold_search"].query("model == @model").set_index(["short_from", "publish_from"]).sort_index()
        np.testing.assert_allclose(actual[expected.columns.drop("model")], expected.drop(columns="model"), rtol=1e-11, atol=1e-10)


def test_sensitivity_preserves_rule_and_exposes_budget_tradeoff():
    from decision_support import sensitivity_results, rule_for
    rules = {m: rule_for(m) for m in ("distilbert", "tfidf_ridge")}
    traffic = sensitivity_results("Traffic")
    low = traffic.query("model == 'distilbert' and value == 2000").set_index("policy")
    assert low.loc["tuned_rule", "clicks_per_1000"] < low.loc["always_publish", "clicks_per_1000"]
    test = sensitivity_results("Test size")
    for value, frame in test.groupby("value"):
        expected = frame.query("policy == 'always_short_test'").iloc[0]
        assert np.isclose(expected.mean_test_impressions, expected.short)
    for m, rule in rules.items():
        assert rule_for(m) == rule == (.55, .7)


def test_historical_actions_follow_applied_budget_and_include_test_clicks():
    from decision_support import historical_action_table
    pair = heldout_cases().pair_id.iloc[0]
    table = historical_action_table(pair, "distilbert", (2000, 200, 800, 1., 1.))
    assert table["Test impressions"].tolist() == [0, 200, 800]
    _, policy = team_modules()
    # Zero CTR gap makes all actions equivalent, with every impression counted.
    result = run_replay(gap_scale=0.)["replays"]["distilbert"][1]
    np.testing.assert_allclose(result[:, 0], result[:, 1], rtol=1e-12)
    np.testing.assert_allclose(result[:, 0], result[:, 2], rtol=1e-12)
