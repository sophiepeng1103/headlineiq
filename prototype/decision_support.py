"""Connect the prototype to the team's unchanged decision analysis.

Main comparisons freeze the team's thresholds. Exploratory threshold views use
only the original tuning stories; they cannot change the evaluation policy.
"""
from functools import lru_cache
import importlib.util
import sys

import numpy as np
import pandas as pd

from prototype import REPO_ROOT, load_validation_data

MODELS = ("distilbert", "tfidf_ridge")
MODEL_NAMES = {"distilbert": "DistilBERT", "tfidf_ridge": "TF-IDF Ridge"}
ACTION_NAMES = {"publish": "Publish now", "short_test": "Run a short A/B test", "full_test": "Run a longer A/B test"}
POLICY_NAMES = {
    "always_publish": "Always publish model choice",
    "always_short_test": "Always short test",
    "always_full_test": "Always longer test",
    "tuned_rule": "Confidence-based rule",
}
SCENARIO_NAMES = {
    "main": "Main scenario",
    "low_traffic": "Lower traffic · 2,000 impressions",
    "high_traffic": "Higher traffic · 20,000 impressions",
    "smaller_pilots": "Smaller test budgets",
    "larger_pilots": "Larger test budgets",
    "smaller_ctr_gaps": "Smaller headline effects",
    "larger_ctr_gaps": "Larger headline effects",
    "lower_confidence": "Lower model confidence",
}
OUTPUTS = REPO_ROOT / "decision_analysis" / "outputs" / "validation_holdout"
SEED = 242
DRAWS = 512
DEFAULT_SCENARIO = (10000, 1000, 4000, 1.0, 1.0)


@lru_cache(maxsize=1)
def team_modules():
    loaded = []
    for stem in ("inputs", "policy"):
        alias = f"headlineiq_team_{stem}"
        path = REPO_ROOT / "decision_analysis" / f"{stem}.py"
        spec = importlib.util.spec_from_file_location(alias, path)
        if spec is None or spec.loader is None:
            raise RuntimeError(f"Could not load {path.name}.")
        module = importlib.util.module_from_spec(spec)
        # dataclasses resolves annotations against the defining module.
        sys.modules[alias] = module
        spec.loader.exec_module(module)
        loaded.append(module)
    return tuple(loaded)


@lru_cache(maxsize=1)
def saved_results():
    return {
        name: pd.read_csv(OUTPUTS / f"{name}.csv")
        for name in ("chosen_rules", "policy_results", "comparisons", "scenarios", "threshold_search")
    }


def rule_for(model):
    rows = saved_results()["chosen_rules"]
    row = rows.loc[rows["model"].eq(model)].iloc[0]
    return float(row["short_from"]), float(row["publish_from"])


def validate_scenario(traffic=10000, short=1000, full=4000, gap_scale=1.0, confidence_scale=1.0):
    budgets = (traffic, short, full)
    if any(not np.isfinite(x) or int(x) != x for x in budgets):
        raise ValueError("Traffic and test sizes must be whole numbers.")
    if not 0 < short < full < traffic:
        raise ValueError("Use 0 < short test < longer test < total impressions.")
    if short % 2 or full % 2:
        raise ValueError("Test sizes must be even for a 50/50 split.")
    if not np.isfinite(gap_scale) or not 0 <= gap_scale <= 2:
        raise ValueError("CTR-gap scale must be between 0 and 2.")
    if not np.isfinite(confidence_scale) or not 0 <= confidence_scale <= 1:
        raise ValueError("Confidence scale must be between 0 and 1.")
    return int(traffic), int(short), int(full), float(gap_scale), float(confidence_scale)


@lru_cache(maxsize=1)
def validation_splits():
    inputs, _ = team_modules()
    return inputs.split_validation(inputs.load_data(MODELS, "val"), SEED)


def recommendation(probability, model):
    p = float(probability)
    if not np.isfinite(p) or not 0 <= p <= 1:
        raise ValueError("Win probability must be a finite value from 0 to 1.")
    _, policy = team_modules()
    index = int(policy.choices(np.array([p]), rule_for(model))[0])
    action = policy.ACTIONS[index]
    return {"action": action, "label": ACTION_NAMES[action], "confidence": max(p, 1 - p), "index": index}


@lru_cache(maxsize=1)
def heldout_cases():
    _, heldout = validation_splits()
    heldout = heldout.reset_index(drop=True).copy()
    arms = load_validation_data().set_index("arm_id")
    for side in ("a", "b"):
        heldout[f"headline_{side}"] = heldout[f"arm_id_{side}"].map(arms["headline"])
    for model in MODELS:
        scores = pd.read_csv(
            REPO_ROOT / "results" / f"scores_{model}.csv", dtype={"arm_id": str}
        ).set_index("arm_id", verify_integrity=True)
        if scores["split"].eq("test").any():
            raise ValueError("Historical examples must use development scores only.")
        for side in ("a", "b"):
            heldout[f"score_{side}_{model}"] = heldout[f"arm_id_{side}"].map(scores["score"])
    required = ["headline_a", "headline_b"] + [f"score_{side}_{m}" for m in MODELS for side in ("a", "b")]
    if heldout[required].isna().any().any():
        raise ValueError("Some reserved validation titles or predictions are missing.")
    heldout["pair_id"] = heldout["group_id"] + ":" + heldout["arm_id_a"] + ":" + heldout["arm_id_b"]
    return heldout


def case_row(pair_id):
    cases = heldout_cases()
    matches = cases.index[cases["pair_id"].eq(pair_id)]
    if len(matches) != 1:
        raise ValueError("Choose a pair from the reserved validation stories.")
    index = int(matches[0])
    return index, cases.loc[index]


def historical_prediction(pair_id, model):
    _, row = case_row(pair_id)
    probability = float(row[model])  # P(A wins), from the saved calibration output.
    scores = np.array([row[f"score_a_{model}"], row[f"score_b_{model}"]], dtype=float)
    scores -= scores.mean()
    ranking = np.argsort(-scores, kind="stable").tolist()
    matrix = np.array([[0.5, probability], [1 - probability, 0.5]])
    return {
        "model": model,
        "headlines": [str(row["headline_a"]), str(row["headline_b"])],
        "scores": scores.round(4).tolist(),
        "ranking": ranking,
        "p_win": matrix,
        "p_top1_vs_top2": float(matrix[ranking[0], ranking[1]]),
        "input_notes": [],
    }


@lru_cache(maxsize=64)
def run_replay(traffic=10000, short=1000, full=4000, gap_scale=1.0, confidence_scale=1.0):
    """Replay frozen rules; no fitting and no writes to the downloaded analysis."""
    _, policy = team_modules()
    scenario = policy.Scenario("custom", *validate_scenario(traffic, short, full, gap_scale, confidence_scale))
    data = heldout_cases()
    replays, oracle = policy.replay(data, MODELS, scenario, SEED + 2, DRAWS)
    weights = policy.weights_for(data)
    records = []
    for model in MODELS:
        prob, clicks, hits = replays[model]
        for index, action in enumerate(policy.ACTIONS):
            chosen = np.full(len(data), index, dtype=int)
            records.append({
                "model": model,
                "policy": f"always_{action}",
                **policy.summarize(chosen, clicks, hits, oracle, weights, scenario),
            })
        records.append({
            "model": model,
            "policy": "tuned_rule",
            **policy.summarize(policy.choices(prob, rule_for(model)), clicks, hits, oracle, weights, scenario),
        })
    return {"summary": pd.DataFrame(records), "replays": replays, "oracle": oracle}


def historical_action_table(pair_id, model, parameters=DEFAULT_SCENARIO):
    index, _ = case_row(pair_id)
    replay = run_replay(*parameters)
    _, clicks, hits = replay["replays"][model]
    _, policy = team_modules()
    return pd.DataFrame([
        {
            "Action": ACTION_NAMES[action],
            "Expected clicks": float(clicks[index, i]),
            "Test impressions": (0, parameters[1], parameters[2])[i],
            "Higher-CTR headline selected (%)": float(hits[index, i] * 100),
        }
        for i, action in enumerate(policy.ACTIONS)
    ])


def comparison_for_case(pair_id, confidence_scale=1.0):
    _, row = case_row(pair_id)
    records = []
    for model in MODELS:
        p = 0.5 + confidence_scale * (float(row[model]) - 0.5)
        decision = recommendation(p, model)
        records.append({
            "Model": MODEL_NAMES[model],
            "Preferred title": "Neither (tie)" if p == .5 else ("A" if p > .5 else "B"),
            "Win probability (%)": decision["confidence"] * 100,
            "Recommended action": decision["label"],
        })
    return pd.DataFrame(records)


@lru_cache(maxsize=8)
def tuning_replay(parameters=DEFAULT_SCENARIO):
    """Separate source and RNG from evaluation; no evaluation outcomes enter."""
    _, policy = team_modules()
    scenario = policy.Scenario("exploratory_tuning", *validate_scenario(*parameters))
    data, _ = validation_splits()
    replays, oracle = policy.replay(data, MODELS, scenario, SEED + 1, DRAWS)
    return data, replays, oracle, scenario


@lru_cache(maxsize=16)
def threshold_grid(model, parameters=DEFAULT_SCENARIO):
    """Reproduce the team's candidate grid, only on threshold-selection stories."""
    _, policy = team_modules()
    data, replays, _, _ = tuning_replay(parameters)
    prob, clicks, _ = replays[model]
    # Discard the fitted rule. The app always reads main rules from chosen_rules.csv.
    try:
        _, grid = policy.fit_rule(prob, clicks, policy.weights_for(data))
    except ValueError:  # Confidence scaled to zero: no rule uses all three actions.
        return pd.DataFrame(columns=["short_from", "publish_from", "mean_clicks", "clicks_per_1000"])
    return grid.assign(clicks_per_1000=1000 * grid.mean_clicks / parameters[0])


def exploratory_threshold_summary(model, low, high, parameters=DEFAULT_SCENARIO):
    """Manual preview is tuning-only; it never flows into run_replay()."""
    if not np.isfinite([low, high]).all() or not .5 <= low <= high <= 1.01:
        raise ValueError("Use 50% ≤ short-test threshold ≤ publish threshold ≤ 101%.")
    _, policy = team_modules()
    data, replays, oracle, scenario = tuning_replay(parameters)
    prob, clicks, hits = replays[model]
    return policy.summarize(policy.choices(prob, (low, high)), clicks, hits, oracle, policy.weights_for(data), scenario)


def sensitivity_points(dimension, parameters=DEFAULT_SCENARIO):
    """Vary one assumption; traffic scales test budgets at their current shares."""
    traffic, short, full, gap, confidence = parameters
    if dimension == "Traffic":
        values = sorted(set([2000, 5000, 10000, 15000, 20000, traffic]))
        candidates = [(n, (n, int(round(n * short / traffic / 2)) * 2, int(round(n * full / traffic / 2)) * 2, gap, confidence)) for n in values]
    elif dimension == "Test size":
        candidates = [(factor, (traffic, int(round(short * factor / 2)) * 2, int(round(full * factor / 2)) * 2, gap, confidence)) for factor in (.5, .75, 1., 1.25, 1.5)]
    elif dimension == "CTR gap":
        candidates = [(x, (traffic, short, full, x, confidence)) for x in sorted(set([.5, .75, 1., 1.25, 1.5, gap]))]
    elif dimension == "Confidence":
        candidates = [(x, (traffic, short, full, gap, x)) for x in sorted(set([.5, .625, .75, .875, 1., confidence]))]
    else:
        raise ValueError("Unknown sensitivity dimension.")
    valid = []
    for value, scenario in candidates:
        try:
            validate_scenario(*scenario)
            valid.append((value, scenario))
        except ValueError:
            continue
    return valid


@lru_cache(maxsize=24)
def sensitivity_results(dimension, parameters=DEFAULT_SCENARIO):
    records = []
    for value, scenario in sensitivity_points(dimension, parameters):
        frame = run_replay(*scenario)["summary"].copy()
        frame["value"] = value
        frame["traffic"], frame["short"], frame["full"] = scenario[:3]
        records.append(frame)
    return pd.concat(records, ignore_index=True)


def formatted_policy_table(frame):
    out = frame.copy()
    out["Model"] = out["model"].map(MODEL_NAMES)
    out["Policy"] = out["policy"].map(POLICY_NAMES)
    out["Expected clicks / 1,000"] = out["clicks_per_1000"]
    out["Total expected clicks"] = out["mean_clicks"]
    out["Test impressions"] = out["mean_test_impressions"]
    out["Click regret"] = out["click_regret"]
    out["Higher-CTR title selected (%)"] = out["best_headline_rate"] * 100
    return out[["Model", "Policy", "Expected clicks / 1,000", "Total expected clicks", "Test impressions", "Click regret", "Higher-CTR title selected (%)"]]
