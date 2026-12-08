"""End-to-end checks of editor workflows with the real local assets."""
from pathlib import Path

import numpy as np
import pytest
from streamlit.testing.v1 import AppTest

from prototype import analyze_pair, load_validation_data
from decision_support import heldout_cases, recommendation, run_replay

APP = Path(__file__).resolve().parents[1] / "app.py"
A = "A School Found a New Way to Help Students Learn"
B = "3 Things This School Changed About Learning"


def new_app():
    app = AppTest.from_file(str(APP), default_timeout=60).run()
    assert not app.exception
    return app


def metric(app, label):
    return next(m.value for m in app.metric if m.label == label)


def test_manual_pair_prediction_and_clear_on_edit():
    app = new_app()
    app.text_area(key="headline_a").input(A)
    app.text_area(key="headline_b").input(B)
    app.button(key="analyze").click().run()
    expected = analyze_pair(A, B)
    output = app.session_state["prediction"]
    assert output["ranking"] == expected["ranking"]
    assert np.isclose(output["p_top1_vs_top2"], expected["p_top1_vs_top2"])
    assert any(recommendation(expected["p_top1_vs_top2"], expected["model"])["label"] in m.value for m in app.markdown)
    assert sum('class="headline-row"' in m.value for m in app.markdown) == 4  # live A/B + historical A/B
    p_a = expected["p_top1_vs_top2"] if expected["ranking"][0] == 0 else 1 - expected["p_top1_vs_top2"]
    for p in (p_a, 1 - p_a):
        assert any(f"{p:.1%}</strong>" in m.value for m in app.markdown)
    app.text_area(key="headline_a").input(A + "?").run()
    assert "prediction" not in app.session_state
    assert not app.exception


@pytest.mark.parametrize("a,b", [("", ""), ("One headline", ""), ("Same", "<b>Same</b>")])
def test_invalid_pair(a, b):
    app = new_app()
    app.text_area(key="headline_a").input(a)
    app.text_area(key="headline_b").input(b)
    app.button(key="analyze").click().run()
    assert not app.exception
    assert "two different headlines" in app.error[0].value
    assert "prediction" not in app.session_state


def test_validation_group_loads_exactly_two_arms():
    validation = load_validation_data()
    group = str(validation.group_id.unique()[3])
    expected = validation.loc[validation.group_id.eq(group)].iloc[:2]
    app = new_app()
    app.selectbox(key="validation_group").select(group).run()
    app.button(key="load_case").click().run()
    assert app.text_area(key="headline_a").value == expected.headline.iloc[0]
    assert app.text_area(key="headline_b").value == expected.headline.iloc[1]
    app.button(key="analyze").click().run()
    assert not app.exception and not app.error


def test_historical_distilbert_and_model_switch():
    app = new_app()
    assert app.selectbox(key="analysis_model").value == "distilbert"
    cases = heldout_cases()
    disagree = cases.apply(lambda r: recommendation(r.distilbert, "distilbert")["action"] != recommendation(r.tfidf_ridge, "tfidf_ridge")["action"], axis=1)
    row = cases.loc[disagree].iloc[0]
    app.selectbox(key="historical_group").select(row.group_id).run()
    app.selectbox(key="historical_pair").select(row.pair_id).run()
    assert any(recommendation(row.distilbert, "distilbert")["label"] in m.value for m in app.markdown)
    assert metric(app, "Simulated clicks / 1,000") == "12.671"
    app.selectbox(key="analysis_model").select("tfidf_ridge").run()
    assert metric(app, "Simulated clicks / 1,000") == "12.601"
    assert any(recommendation(row.tfidf_ridge, "tfidf_ridge")["label"] in m.value for m in app.markdown)
    assert not app.exception


def test_scenario_recompute_and_invalid_budget_keeps_previous():
    app = new_app()
    for key, value in (("traffic", 2000), ("short", 200), ("full", 800)):
        app.number_input(key=key).set_value(value)
    app.button(key="apply_scenario").click().run()
    assert app.session_state["parameters"] == (2000, 200, 800, 1., 1.)
    assert metric(app, "Gain vs always publish / 1,000") == "-0.086"
    assert any("fewer simulated clicks" in w.value for w in app.warning)
    app.number_input(key="short").set_value(800)
    app.button(key="apply_scenario").click().run()
    assert "short test < longer test" in app.error[0].value
    assert app.session_state["parameters"] == (2000, 200, 800, 1., 1.)
    assert not app.exception


@pytest.mark.parametrize("dimension", ["Traffic", "Test size", "CTR gap", "Confidence"])
def test_sensitivity_plot_renders_all_dimensions(dimension):
    app = new_app()
    app.radio(key="sensitivity_dimension").set_value(dimension).run()
    assert not app.exception and not app.error
    assert len(app.get("vega_lite_chart")) == 3  # policy + sensitivity + heatmap


def test_manual_threshold_preview_cannot_change_main_comparison():
    app = new_app()
    before = metric(app, "Simulated clicks / 1,000")
    app.select_slider(key="manual_low").set_value(.6)
    app.select_slider(key="manual_high").set_value(.75)
    app.button(key="preview_thresholds").click().run()
    assert metric(app, "Simulated clicks / 1,000") == before
    assert app.session_state["threshold_preview"][2:4] == (.6, .75)
    assert any("No evaluation stories used" in c.value for c in app.caption)
    assert not app.exception


def test_zero_confidence_handles_empty_candidate_search():
    app = new_app()
    app.slider(key="confidence").set_value(0.)
    app.button(key="apply_scenario").click().run()
    assert any("No candidate uses all three actions" in i.value for i in app.info)
    expected = run_replay(confidence_scale=0.)["summary"].query("model == 'distilbert' and policy == 'tuned_rule'").iloc[0]
    assert metric(app, "Simulated clicks / 1,000") == f"{expected.clicks_per_1000:.3f}"
    assert not app.exception
