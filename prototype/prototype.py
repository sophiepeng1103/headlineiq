"""Small local adapter around the team's unchanged prediction code."""
from functools import lru_cache
import importlib.util
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent
REPO_ROOT = ROOT.parent
ARMS_CSV = REPO_ROOT / "data" / "cleaned" / "headline_arms.csv"
MODEL = "tfidf_ridge"


def available_live_models():
    """Offer only models whose local runtime assets are actually present."""
    models = [MODEL]
    if (
        (REPO_ROOT / "models" / "distilbert.pt").exists()
        and importlib.util.find_spec("torch") is not None
        and importlib.util.find_spec("transformers") is not None
    ):
        models.insert(0, "distilbert")
    return models


@lru_cache(maxsize=1)
def prediction_module():
    """Load the downloaded source in place, preserving its model paths."""
    path = REPO_ROOT / "src" / "predict.py"
    spec = importlib.util.spec_from_file_location("headlineiq_repository_predict", path)
    if spec is None or spec.loader is None:
        raise RuntimeError("The local prediction code could not be loaded.")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@lru_cache(maxsize=2)
def load_validation_data(path=ARMS_CSV):
    """Read only identifiers and text; never expose test outcomes in the app."""
    frame = pd.read_csv(
        path,
        usecols=["arm_id", "group_id", "split", "headline"],
        dtype="string",
    )
    validation = frame.loc[frame["split"].eq("val")].copy()
    if validation.empty:
        raise ValueError("No validation stories were found in headline_arms.csv.")
    return validation.sort_values(["group_id", "arm_id"]).reset_index(drop=True)


def prepare_headlines(text):
    clean = prediction_module().clean_text
    headlines, seen, duplicates = [], set(), 0
    for line in text.splitlines():
        headline = clean(line)
        if not headline:
            continue
        if headline in seen:
            duplicates += 1
            continue
        seen.add(headline)
        headlines.append(headline)
    if len(headlines) < 2:
        raise ValueError("Enter at least two different headlines, one per line.")
    if len(headlines) > 30:
        raise ValueError("Compare up to 30 headlines at a time.")
    if any(len(headline) > 1000 for headline in headlines):
        raise ValueError("Keep each headline under 1,000 characters.")
    notes = [f"Merged {duplicates} duplicate headline(s)."] if duplicates else []
    return headlines, notes


def analyze_headlines(text, model=MODEL):
    headlines, notes = prepare_headlines(text)
    if model not in available_live_models():
        raise ValueError("That model's local checkpoint or optional dependencies are missing.")
    output = prediction_module().predict(headlines, model=model)
    output["input_notes"] = notes
    return output


def analyze_pair(headline_a, headline_b, model=MODEL):
    """Keep the editor workflow within the two-arm policy's evaluated scope."""
    clean = prediction_module().clean_text
    headlines = [clean(str(text)) for text in (headline_a, headline_b)]
    if not all(headlines) or headlines[0] == headlines[1]:
        raise ValueError("Enter two different headlines for the same story.")
    if any(len(text) > 1000 for text in headlines):
        raise ValueError("Keep each headline under 1,000 characters.")
    if model not in available_live_models():
        raise ValueError("That model's checkpoint or optional dependencies are missing.")
    output = prediction_module().predict(headlines, model=model)
    output["input_notes"] = []
    return output
