# HeadlineIQ Prototype

The prototype helps an editor compare two headlines for the same story and image,
then decide whether to publish the preferred headline or run an A/B test. It
connects the headline models with the decision analysis in a Streamlit interface.

## What the prototype covers

1. **Compare headlines.** Enter two English headlines or load a validation example
   by group_id. See relative scores, calibrated win probabilities, the preferred
   headline and a recommended action.
2. **Historical cases.** Compare saved DistilBERT and TF-IDF predictions and the
   simulated outcomes of publishing, short-testing and longer-testing.
3. **Policy comparison.** Compare the confidence rule with always publishing,
   always short-testing and always longer-testing. See clicks per 1,000
   impressions, total clicks, testing traffic and action shares.
4. **Sensitivity.** Explore traffic, test-size, CTR-gap and confidence curves,
   plus a threshold heatmap on the original selection stories.
5. **Methods.** Read assumptions, sources and limitations.

Use **Analysis model** to switch models. Adjust historical simulations under
**Traffic & assumptions**, then select **Apply scenario**.

## How to run

Use Python 3.12. From the `headlineiq` repository root:

```bash
cd prototype
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

Then start the app:

```bash
python -m streamlit run app.py
```

Open **http://localhost:8501**; **Control-C** stops the server. On later runs,
activate the existing environment and start the app again. On Windows, replace
`source .venv/bin/activate` with `.venv\Scripts\activate`. On macOS,
`run.command` can start the app after dependencies are installed.

Run from `prototype/` so Streamlit reads its configuration.
The localhost address works on the computer running Streamlit.

## Decision rule

The rule reads `chosen_rules.csv` and uses the preferred headline's confidence,
`max(p, 1-p)`:

| Confidence | Editor's action |
| --- | --- |
| Below 55% | Run the longer A/B test |
| 55% to below 70% | Run the short A/B test |
| 70% or higher | Publish immediately |

The default budget is **10,000 impressions**: **1,000** for a short test or
**4,000** for a longer test. Test traffic is split equally; the remainder goes
to the winner. Testing is part of the total budget, and clicks from both stages
count. Test sizes must be even and satisfy `0 < short < longer < total`.

Main comparisons retain the saved thresholds, reserved validation stories and
group weighting. The heatmap and manual preview use selection stories only.

## Models and data

New headlines use **TF-IDF Ridge** with its saved calibrator. Historical cases
also support **DistilBERT** through saved predictions, without live inference.
For live DistilBERT, place a compatible checkpoint at the following path
(relative to the repository root):
`models/distilbert.pt`, install the optional dependencies and restart:

```bash
python -m pip install -r requirements-distilbert.txt
```

The prototype uses these existing project files:

| File or folder | Use |
| --- | --- |
| `src/predict.py` | Scores and calibrated probabilities for new titles |
| `models/` | Trained model and calibrators |
| `data/cleaned/headline_arms.csv` | Headline text and validation examples |
| `data/cleaned/pairs.csv` | Historical pairs, CTRs and story identifiers |
| `results/scores_*.csv` and `results/pwin_*.csv` | Saved model scores and probabilities |
| `decision_analysis/` | Simulation calculations, selected rules and saved results |

Keep `prototype/` inside the complete repository, alongside `src/`, `models/`,
`data/`, `results/` and `decision_analysis/`.

## Checks and limitations

To check the interface and reproduce the saved analysis:

```bash
python -m pip install -r requirements-dev.txt
python -m pytest tests -q
python verify_results.py
```

Scores and win probabilities are not absolute CTRs. Historical CTRs are replay
inputs, unavailable for new headlines. Click gains are simulation estimates;
the app does not run real A/B tests.

Data come from the [Upworthy Research Archive](https://doi.org/10.1038/s41597-021-00934-7)
(Matias et al., 2021; CC BY 4.0). Nunito's font license is included in `assets/`.

## AI use

Codex was used to assist with the Streamlit interface, integration code and tests.
The models, calibrators and decision calculations come from the team's existing work.
