"""HeadlineIQ: a local, two-headline decision-support proof of concept."""
import base64
from html import escape
from pathlib import Path

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

from prototype import analyze_pair, available_live_models, load_validation_data
from decision_support import (
    ACTION_NAMES, DEFAULT_SCENARIO, MODEL_NAMES, MODELS, POLICY_NAMES,
    comparison_for_case, exploratory_threshold_summary, heldout_cases,
    historical_action_table, historical_prediction, recommendation, rule_for,
    run_replay, saved_results, sensitivity_results, team_modules, threshold_grid,
    validate_scenario, validation_splits,
)

ROOT = Path(__file__).resolve().parent
RED, BLACK, GRAY = "#CC0000", "#151515", "#858585"
POLICY_COLORS = [GRAY, "#A36C38", "#3F6676", RED]
st.set_page_config(page_title="HeadlineIQ | The editor's desk", page_icon="H", layout="wide")
font = base64.b64encode((ROOT / "assets/Nunito.ttf").read_bytes()).decode()
st.markdown(
    f"<style>@font-face{{font-family:HeadlineNumbers;src:url(data:font/ttf;base64,{font}) format('truetype');font-weight:500 800;font-display:swap;}}"
    + (ROOT / "style.css").read_text() + "</style>", unsafe_allow_html=True,
)


def chart_style(chart):
    return chart.configure_view(stroke=None).configure_axis(
        labelFont="HeadlineNumbers", titleFont="Arial", labelColor=BLACK,
        titleColor=BLACK, gridColor="#EEEEEE", domainColor="#BBBBBB",
        labelFontSize=12, titleFontSize=12, titlePadding=12,
    ).configure_legend(
        labelFont="Arial", labelFontSize=12, title=None, orient="bottom",
        labelLimit=260, columns=1,
    )


def clear_prediction():
    st.session_state.pop("prediction", None)
    st.session_state.pop("input_error", None)


def load_case():
    group = load_validation_data()
    group = group.loc[group.group_id.eq(st.session_state.validation_group)].iloc[:2]
    clear_prediction()
    st.session_state.headline_a, st.session_state.headline_b = group.headline.tolist()


def reset_pair():
    st.session_state.pop("historical_pair", None)


def pair_probability(result):
    # Retain full precision from the upstream predictor, rather than its rounded matrix.
    p = float(result["p_top1_vs_top2"])
    return p if result["ranking"][0] == 0 else 1 - p


def show_pair(result, parameters, historical=False):
    p_a = pair_probability(result)
    adjusted = .5 + parameters[4] * (p_a - .5) if historical else p_a
    preferred = 0 if adjusted >= .5 else 1
    decision = recommendation(adjusted, result["model"])
    low, high = rule_for(result["model"])
    tied = adjusted == .5
    lead_label = ("No preference under this scenario" if historical else "No preferred headline") if tied else f'Preferred headline · {"AB"[preferred]}'
    lead_title = "50% confidence in either title" if tied else result["headlines"][preferred]
    st.markdown(
        f'<div class="result-lead"><span class="red-label">{lead_label}</span>'
        f'<h2>{escape(lead_title)}</h2></div>',
        unsafe_allow_html=True,
    )
    for i, (title, score) in enumerate(zip(result["headlines"], result["scores"])):
        probability = p_a if i == 0 else 1 - p_a
        st.markdown(
            '<div class="headline-row">'
            f'<div class="title-letter">{"AB"[i]}</div><div class="title-copy">{escape(title)}</div>'
            f'<div class="headline-figures"><strong>{probability:.1%}</strong><span>calibrated win probability</span>'
            f'<b>{score:+.4f}</b><span>relative score</span></div></div>',
            unsafe_allow_html=True,
        )
    traffic, short, full, _, _ = parameters
    size = (0, short, full)[decision["index"]]
    plan = (
        f"All {traffic:,} impressions go to the preferred headline."
        if size == 0 else
        f"{size // 2:,} impressions per headline, then {traffic - size:,} for the test winner."
    )
    st.markdown(
        f'<div class="action"><h3>{decision["label"]}</h3><p>{plan}</p></div>',
        unsafe_allow_html=True,
    )
    if historical and parameters[4] != 1:
        st.caption(f"Action uses {decision['confidence']:.1%} scenario confidence after scaling; the probabilities above remain the saved calibrated estimates.")
    st.caption(f"Fixed rule: <{low:.0%} longer test · {low:.0%}–<{high:.0%} short test · ≥{high:.0%} publish.")
    for warning in result.get("warnings", []):
        st.warning(warning)


def scenario_controls():
    st.session_state.setdefault("parameters", DEFAULT_SCENARIO)
    n, s, f, g, c = st.session_state.parameters
    with st.expander(f"Traffic & assumptions · {n:,} total / {s:,} short / {f:,} longer"):
        with st.form("scenario_form"):
            cols = st.columns(3)
            with cols[0]:
                traffic = st.number_input("Total impressions", min_value=6, max_value=100000, value=n, step=1000, key="traffic")
            with cols[1]:
                short = st.number_input("Short-test impressions", min_value=2, max_value=99998, value=s, step=100, key="short")
            with cols[2]:
                full = st.number_input("Longer-test impressions", min_value=4, max_value=99998, value=f, step=100, key="full")
            cols = st.columns(2)
            with cols[0]:
                gap = st.slider("CTR-gap scale", 0., 2., g, .05, key="gap")
            with cols[1]:
                confidence = st.slider("Confidence scale", 0., 1., c, .05, key="confidence")
            st.caption("Testing uses part of the total traffic budget, split 50/50. Scales apply to historical simulations; new-title probabilities remain calibrated model outputs.")
            apply = st.form_submit_button("Apply scenario", type="primary", key="apply_scenario")
        if apply:
            try:
                st.session_state.parameters = validate_scenario(traffic, short, full, gap, confidence)
                st.session_state.pop("scenario_error", None)
                st.rerun()
            except ValueError as exc:
                st.session_state.scenario_error = str(exc)
        if st.session_state.get("scenario_error"):
            st.error(st.session_state.scenario_error)
            st.caption("The previous valid scenario remains active.")
    return st.session_state.parameters


def render_live(parameters):
    editor, output = st.columns([1, 1.15], gap="large")
    with editor:
        st.subheader("Two headlines. One story.")
        st.write("Keep the story and accompanying image the same.")
        models = available_live_models()
        if len(models) > 1:
            model = st.selectbox("Live model", models, format_func=MODEL_NAMES.get, key="live_model", on_change=clear_prediction)
        else:
            model = models[0]
            st.markdown(f"**Live model: {MODEL_NAMES[model]}**")
            st.caption("DistilBERT checkpoint unavailable. Its saved predictions are in Historical cases.")
        st.text_area("Headline A", key="headline_a", height=110, max_chars=1000, on_change=clear_prediction, placeholder="Enter the first English headline")
        st.text_area("Headline B", key="headline_b", height=110, max_chars=1000, on_change=clear_prediction, placeholder="Enter an alternative for the same story")
        if st.button("Analyze headlines", type="primary", key="analyze", width="stretch"):
            try:
                with st.spinner("Comparing headlines…"):
                    st.session_state.prediction = analyze_pair(st.session_state.headline_a, st.session_state.headline_b, model)
                st.session_state.pop("input_error", None)
            except Exception as exc:
                # Optional DistilBERT may lack a cached base tokenizer or have an incompatible checkpoint.
                st.session_state.pop("prediction", None)
                st.session_state.input_error = f"Prediction could not run: {exc}"
        if st.session_state.get("input_error"):
            st.error(st.session_state.input_error)
        with st.expander("Load a validation pair"):
            validation = load_validation_data()
            st.selectbox("group_id", validation.group_id.unique().tolist(), key="validation_group")
            st.button("Load two headlines", key="load_case", on_click=load_case)
            st.caption("First two arms in this group from headline_arms.csv, split = val.")
    with output:
        if st.session_state.get("prediction"):
            show_pair(st.session_state.prediction, parameters)
        else:
            st.markdown(
                '<div class="empty-result"><h2>Choose the wording.<br>Then choose when to test.</h2>'
                '<p>The comparison will show each title’s relative score, calibrated win probability and the recommended action.</p></div>',
                unsafe_allow_html=True,
            )
        st.caption("Relative scores and pairwise win probabilities are not absolute CTRs. Expected clicks and uplift cannot be inferred for new headlines.")


def render_history(parameters, model):
    cases = heldout_cases()
    st.subheader("Replay a historical decision")
    left, right = st.columns([1, 1.15], gap="large")
    with left:
        group_id = st.selectbox("Comparison group", cases.group_id.unique().tolist(), key="historical_group", on_change=reset_pair)
        pairs = cases.loc[cases.group_id.eq(group_id)]
        labels = {row.pair_id: f"{str(row.arm_id_a)[-6:]} vs {str(row.arm_id_b)[-6:]}" for row in pairs.itertuples()}
        pair_id = st.selectbox("Headline pair", pairs.pair_id.tolist(), format_func=labels.get, key="historical_pair")
        st.caption(f"Saved {MODEL_NAMES[model]} predictions · Reserved validation stories")
        result = historical_prediction(pair_id, model)
        show_pair(result, parameters, historical=True)
    with right:
        st.markdown("### Simulated clicks, including the test")
        actions = historical_action_table(pair_id, model, parameters).copy()
        actions["Clicks / 1,000"] = 1000 * actions["Expected clicks"] / parameters[0]
        st.dataframe(
            actions[["Action", "Expected clicks", "Clicks / 1,000", "Test impressions"]],
            hide_index=True, width="stretch",
            column_config={
                "Expected clicks": st.column_config.NumberColumn(format="%.2f"),
                "Clicks / 1,000": st.column_config.NumberColumn(format="%.3f"),
                "Test impressions": st.column_config.NumberColumn(format="%d"),
            },
        )
        index = cases.index[cases.pair_id.eq(pair_id)][0]
        row = cases.loc[index]
        mean = (row.ctr_a + row.ctr_b) / 2
        rate_a, rate_b = np.clip(mean + parameters[3] * (np.array([row.ctr_a, row.ctr_b]) - mean), 0, 1)
        st.caption(f"Historical CTR inputs: A {row.ctr_a:.3%} · B {row.ctr_b:.3%}. Scenario rates: A {rate_a:.3%} · B {rate_b:.3%}. These outcomes are unavailable for new titles.")
        st.markdown("### Same pair, different model")
        st.dataframe(comparison_for_case(pair_id, parameters[4]), hide_index=True, width="stretch",
                     column_config={"Win probability (%)": st.column_config.NumberColumn(format="%.1f")})
        st.caption("Switch the analysis model above to see its scores, confidence and action. Confidence scaling changes the simulation decision, not the saved calibration.")


def compact_policy_table(frame, traffic):
    table = frame.copy()
    table["Policy"] = table.policy.map(POLICY_NAMES)
    table["Clicks / 1,000"] = table.clicks_per_1000
    table["Expected clicks"] = table.mean_clicks
    table["Testing traffic"] = table.mean_test_impressions
    table["Testing (%)"] = table.mean_test_impressions / traffic * 100
    for action, label in (("publish", "Publish (%)"), ("short_test", "Short (%)"), ("full_test", "Longer (%)")):
        table[label] = table[f"{action}_share"] * 100
    return table[["Policy", "Clicks / 1,000", "Expected clicks", "Testing traffic", "Testing (%)", "Publish (%)", "Short (%)", "Longer (%)"]]


def draw_policy_comparison(frame):
    plot = frame.assign(Policy=frame.policy.map(POLICY_NAMES))
    lo, hi = plot.clicks_per_1000.min(), plot.clicks_per_1000.max()
    pad = max(.05, (hi - lo) * .2)
    chart = alt.Chart(plot).mark_point(filled=True, size=130).encode(
        x=alt.X("clicks_per_1000:Q", title="Simulated clicks per 1,000 impressions", scale=alt.Scale(domain=[lo - pad, hi + pad], zero=False)),
        y=alt.Y("Policy:N", title=None, sort=list(POLICY_NAMES.values()), axis=alt.Axis(labelLimit=230)),
        color=alt.Color("Policy:N", scale=alt.Scale(domain=list(POLICY_NAMES.values()), range=POLICY_COLORS), legend=None),
        tooltip=["Policy:N", alt.Tooltip("clicks_per_1000:Q", format=".3f", title="Clicks / 1,000"), alt.Tooltip("mean_test_impressions:Q", format=",.0f", title="Test impressions")],
    ).properties(height=270)
    st.altair_chart(chart_style(chart), width="stretch", theme=None)


def render_policies(parameters, model):
    frame = run_replay(*parameters)["summary"]
    selected = frame.loc[frame.model.eq(model)]
    rule = selected.loc[selected.policy.eq("tuned_rule")].iloc[0]
    base = selected.loc[selected.policy.eq("always_publish")].iloc[0]
    st.subheader(f"{MODEL_NAMES[model]} · fixed 55% / 70% rule")
    cols = st.columns(3)
    cols[0].metric("Simulated clicks / 1,000", f"{rule.clicks_per_1000:.3f}")
    cols[1].metric("Gain vs always publish / 1,000", f"{rule.clicks_per_1000 - base.clicks_per_1000:+.3f}")
    cols[2].metric("Average testing traffic", f"{rule.mean_test_impressions:,.0f}")
    cols[2].caption(f"{rule.mean_test_impressions / parameters[0]:.1%} of the total budget")
    if rule.clicks_per_1000 < base.clicks_per_1000:
        st.warning("The fixed rule produces fewer simulated clicks than always publishing in this scenario.")
    draw_policy_comparison(selected)
    table = compact_policy_table(selected, parameters[0])
    st.dataframe(table, hide_index=True, width="stretch",
                 column_config={name: st.column_config.NumberColumn(format="%.3f" if name == "Clicks / 1,000" else "%.1f") for name in table.columns[1:]})
    st.caption("Every row uses the same total traffic. Testing traffic is included in that budget; expected clicks include both the test and the rollout.")
    rules = frame.loc[frame.policy.eq("tuned_rule")].copy()
    _, policy = team_modules()
    data = heldout_cases()
    weights = policy.weights_for(data)
    replayed = run_replay(*parameters)["replays"]
    actions = [policy.choices(replayed[m][0], rule_for(m)) for m in MODELS]
    disagreement = np.average(actions[0] != actions[1], weights=weights)
    st.markdown("### What changes with the model?")
    model_table = compact_policy_table(rules, parameters[0])
    model_table.insert(0, "Model", rules.model.map(MODEL_NAMES).to_numpy())
    model_table = model_table.drop(columns="Policy")
    st.dataframe(model_table, hide_index=True, width="stretch",
                 column_config={name: st.column_config.NumberColumn(format="%.3f" if name == "Clicks / 1,000" else "%.1f") for name in model_table.columns[1:]})
    st.caption(f"Group-weighted action disagreement: {disagreement:.1%}. Results are simulation estimates, without uncertainty intervals, rather than demonstrated deployment effects.")
    st.download_button("Download policy comparison", table.to_csv(index=False), "headlineiq_policy_comparison.csv", "text/csv", key="download_policies")
    if parameters == DEFAULT_SCENARIO:
        saved = saved_results()["policy_results"].query("scenario == 'main'").set_index(["model", "policy"]).sort_index()
        actual = frame.set_index(["model", "policy"]).sort_index()
        columns = ["mean_clicks", "clicks_per_1000", "mean_test_impressions", "publish_share", "short_test_share", "full_test_share"]
        error = np.max(np.abs(actual[columns].to_numpy() - saved[columns].to_numpy()))
        st.caption(f"Default scenario verified against the repository’s saved results · maximum absolute difference {error:.1e}.")
    else:
        st.caption("Custom scenario · thresholds remain fixed at the validation-selected values.")


def render_sensitivity(parameters, model):
    st.subheader("How robust is the decision?")
    dimension = st.radio("Vary one assumption", ["Traffic", "Test size", "CTR gap", "Confidence"], horizontal=True, key="sensitivity_dimension")
    with st.spinner("Replaying the fixed policies…"):
        data = sensitivity_results(dimension, parameters)
    selected = data.loc[data.model.eq(model)].copy()
    selected["Policy"] = selected.policy.map(POLICY_NAMES)
    xlabel = {
        "Traffic": "Total impressions", "Test size": "Multiplier on both test sizes",
        "CTR gap": "CTR-gap scale", "Confidence": "Confidence scale",
    }[dimension]
    descriptions = {
        "Traffic": "Both tests keep their current shares of total traffic; even test sizes are rounded.",
        "Test size": "Both test budgets change together. Total traffic stays fixed; invalid budgets are omitted.",
        "CTR gap": "Historical rates move around their pair mean, then are clipped to [0, 1].",
        "Confidence": "Scenario probability = 0.5 + scale × (calibrated probability − 0.5).",
    }
    chart = alt.Chart(selected).mark_line(point=alt.OverlayMarkDef(filled=True, size=55)).encode(
        x=alt.X("value:Q", title=xlabel, scale=alt.Scale(zero=False), axis=alt.Axis(tickCount=6)),
        y=alt.Y("clicks_per_1000:Q", title="Simulated clicks / 1,000", scale=alt.Scale(zero=False)),
        color=alt.Color("Policy:N", scale=alt.Scale(domain=list(POLICY_NAMES.values()), range=POLICY_COLORS)),
        strokeDash=alt.StrokeDash("policy:N", legend=None),
        tooltip=["Policy:N", alt.Tooltip("value:Q", title=xlabel), alt.Tooltip("clicks_per_1000:Q", format=".3f"), "traffic:Q", "short:Q", "full:Q"],
    ).properties(height=390)
    st.altair_chart(chart_style(chart), width="stretch", theme=None)
    st.caption(descriptions[dimension] + " Original evaluation stories and group weights; fixed thresholds throughout.")
    with st.expander("Sensitivity values"):
        st.dataframe(selected[["value", "Policy", "clicks_per_1000", "mean_test_impressions", "publish_share", "short_test_share", "full_test_share"]], hide_index=True, width="stretch")
        st.download_button("Download sensitivity values", selected.to_csv(index=False), "headlineiq_sensitivity.csv", "text/csv", key="download_sensitivity")
    st.markdown("### Explore thresholds on selection stories")
    st.write("This view uses only the original threshold-selection stories. Main comparisons keep the saved 55% / 70% rule.")
    with st.spinner("Replaying threshold-selection stories…"):
        grid = threshold_grid(model, parameters).copy()
    if grid.empty:
        st.info("No candidate uses all three actions under this confidence assumption. Increase the confidence scale to display the team’s threshold search.")
    else:
        # Discrete cells retain the exact candidate grid, including 101% ('never publish').
        base = alt.Chart(grid).encode(
            x=alt.X("publish_from:O", title="Publish at confidence ≥", axis=alt.Axis(labelAngle=0, labelExpr="format(datum.value, '.0%')")),
            y=alt.Y("short_from:O", title="Short test at confidence ≥", sort="descending", axis=alt.Axis(labelExpr="format(datum.value, '.0%')")),
        )
        cells = base.mark_rect(stroke="white", strokeWidth=2).encode(
            color=alt.Color("clicks_per_1000:Q", title="Clicks / 1,000", scale=alt.Scale(range=["#FFF1F1", "#CC0000"]), legend=alt.Legend(orient="bottom", direction="horizontal", columns=1)),
            tooltip=[alt.Tooltip("short_from:Q", format=".0%", title="Short from"), alt.Tooltip("publish_from:Q", format=".0%", title="Publish from"), alt.Tooltip("clicks_per_1000:Q", format=".3f", title="Tuning clicks / 1,000")],
        )
        low, high = rule_for(model)
        marker = base.transform_filter((alt.datum.short_from == low) & (alt.datum.publish_from == high)).mark_rect(fillOpacity=0, stroke=BLACK, strokeWidth=4)
        st.altair_chart(chart_style((cells + marker).properties(height=390)), width="stretch", theme=None)
        st.caption("Black outline: saved rule. Blank cells were excluded by the team’s search because they did not use all three actions. 101% means never publish immediately. Hover for values.")
    with st.expander("Manual thresholds · exploratory"):
        with st.form("threshold_form"):
            cols = st.columns(2)
            options = list(team_modules()[1].THRESHOLDS)
            with cols[0]:
                low = st.select_slider("Short test from", options=options, value=rule_for(model)[0], format_func=lambda x: f"{x:.0%}", key="manual_low")
            with cols[1]:
                high = st.select_slider("Publish from", options=options, value=rule_for(model)[1], format_func=lambda x: f"{x:.0%}", key="manual_high")
            submitted = st.form_submit_button("Preview on selection stories", key="preview_thresholds")
        if submitted:
            try:
                preview = exploratory_threshold_summary(model, low, high, parameters)
                st.session_state.threshold_preview = (model, parameters, low, high, preview)
                st.session_state.pop("threshold_error", None)
            except ValueError as exc:
                st.session_state.threshold_error = str(exc)
        preview = st.session_state.get("threshold_preview")
        if preview and preview[:2] == (model, parameters):
            _, _, low, high, summary = preview
            st.metric("Exploratory tuning clicks / 1,000", f"{summary['clicks_per_1000']:.3f}")
            st.caption(f"Preview rule {low:.0%} / {high:.0%} · publish {summary['publish_share']:.1%} / short {summary['short_test_share']:.1%} / longer {summary['full_test_share']:.1%}. No evaluation stories used; main rule unchanged.")
        if st.session_state.get("threshold_error"):
            st.error(st.session_state.threshold_error)


def render_methods():
    tune, evaluation = validation_splits()
    st.subheader("Assumptions & sources")
    st.markdown(
        "**The decision.** Choose one of two English headlines for the same story and image. "
        "The objective is total expected clicks within a fixed impression budget. Each simulated test "
        "splits its traffic evenly, selects the title with more clicks (ties split 50/50), and gives "
        "the rest of the traffic to that title.\n\n"
        "**What the model estimates.** A relative score and a calibrated pairwise win probability. "
        "Neither is an absolute CTR. New-title click counts or uplift require additional information "
        "and are deliberately absent. Live inference reuses the team's predictor, trained model and calibrator. "
        "Historical cases use the saved predictions, including DistilBERT without its live checkpoint.\n\n"
        "**Historical simulation.** Historical CTRs stand in for true click rates and are assumed stable. "
        "CTR-gap scaling changes rates around the pair mean, clipped to [0, 1]. Confidence scaling "
        "shrinks probabilities toward 50%; it does not recalibrate the model. Scaled values are scenario "
        "assumptions, while the headline probabilities remain the saved calibrated estimates."
    )
    st.markdown(
        f"**Separate selection and evaluation.** The team's story split (seed 242) gives "
        f"{len(tune):,} threshold-selection pairs across {tune.story_cluster.nunique():,} stories, "
        f"and {len(evaluation):,} reserved pairs across {evaluation.story_cluster.nunique():,} stories "
        f"({evaluation.group_id.nunique():,} comparison groups). The heatmap and manual previews use only "
        "selection stories. Main comparisons use only reserved stories and the thresholds in chosen_rules.csv. "
        "No official test outcomes are evaluated here. Pair weights sum to one within each comparison group; "
        "groups have equal total weight.\n\n"
        "**Reproduction.** The unchanged team replay uses 512 binomial draws, seed 243 on selection stories "
        "and 244 on reserved stories. Clicks during testing are counted analytically; simulation estimates "
        "how often each title wins the test. The default scenario and all eight saved scenarios are checked "
        "against the saved analysis. These estimates have Monte Carlo noise and no uncertainty intervals.\n\n"
        "**Limits.** Upworthy's 2013–2015 experiments are not a validated sample of current publishers. "
        "Historical outcomes are available for replay, not for a new editor decision. Policy differences "
        "are simulation estimates, not demonstrated real-world or causal effects. Benefits can disappear "
        "under low traffic or small headline effects. This proof of concept does not run real A/B tests."
    )
    st.markdown(
        "**Team sources** · [Repository](https://github.com/am12523/headlineiq) · "
        "[Prediction code](https://github.com/am12523/headlineiq/blob/ae9892f7b1a02432081fa832fddb0cb4bc7ae539/src/predict.py) · "
        "[Decision analysis](https://github.com/am12523/headlineiq/tree/ebed75b7e7c0f62361f5da70f7fb3c2042127699/decision_analysis)\n\n"
        "Repository sources: src/predict.py; models and calibration files; results/scores_*.csv and "
        "pwin_*.csv; data/cleaned/headline_arms.csv and pairs.csv; decision_analysis notebook, scripts and "
        "outputs/validation_holdout/*.csv. Source files are unchanged and SHA-256 manifests are included.\n\n"
        "**Data attribution.** Matias, Munger, Aubin Le Quere & Ebersole (2021), "
        "[Upworthy Research Archive](https://doi.org/10.1038/s41597-021-00934-7), CC BY 4.0. "
        "Nunito number font by Vernon Adams, Jacques Le Bailly and Cyreal, SIL Open Font License "
        "(included in assets). The interface takes editorial color inspiration from CNN; it is not affiliated with CNN.\n\n"
        "**AI use.** OpenAI Codex assisted with interface implementation, adapters, documentation and "
        "verification tests. Prediction models, calibrators, selected thresholds and simulation calculations "
        "come from the team's supplied work. Team members remain responsible for checking and explaining the submission."
    )


st.markdown(
    '<header class="masthead"><div class="brand">Headline<span>IQ</span></div>'
    '<div class="edition">THE EDITOR’S DESK</div></header>', unsafe_allow_html=True,
)
try:
    saved_results()
    title, model_col = st.columns([3, 1])
    with title:
        st.title("Headline decisions")
    with model_col:
        analysis_model = st.selectbox("Analysis model", MODELS, format_func=MODEL_NAMES.get, key="analysis_model")
    parameters = scenario_controls()
    tabs = st.tabs(["Compare headlines", "Historical cases", "Policy comparison", "Sensitivity", "Methods"])
    with tabs[0]:
        render_live(parameters)
    with tabs[1]:
        render_history(parameters, analysis_model)
    with tabs[2]:
        render_policies(parameters, analysis_model)
    with tabs[3]:
        render_sensitivity(parameters, analysis_model)
    with tabs[4]:
        render_methods()
except (FileNotFoundError, OSError) as exc:
    st.error("A required repository file is missing. Place prototype/ inside the complete HeadlineIQ repository and follow prototype/README.md.")
    with st.expander("Details"):
        st.code(str(exc))
st.markdown('<footer>HeadlineIQ <span>IEOR 242A · Group 19 · Proof of concept</span></footer>', unsafe_allow_html=True)
