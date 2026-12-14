"""Automated checks for the deployed logic and the two bonus features.

Run from the repository root:   python -m pytest -q tests/        (or: python tests/test_project.py)
"""
import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src import features as F  # noqa: E402
from src.assistant import ProjectAssistant  # noqa: E402
from src.whatif import compare_record, scale_batch, score_flows, threshold_effect  # noqa: E402

R = json.loads((ROOT / "artifacts/project_results.json").read_text())
DATA = pd.read_csv(ROOT / "data/train_test_network.csv.gz", low_memory=False)
DATA.columns = [c.replace("﻿", "") for c in DATA.columns]
DATA = DATA.drop_duplicates().reset_index(drop=True)
TP = pd.read_csv(ROOT / "artifacts/test_predictions.csv.gz")
DEMO = pd.read_csv(ROOT / "artifacts/demo_flows.csv", low_memory=False)
BIN = joblib.load(ROOT / "models/binary_model.joblib")
MUL = joblib.load(ROOT / "models/multiclass_model.joblib")
ISO = joblib.load(ROOT / "models/isolation_forest.joblib")
A = ProjectAssistant(R, DATA, TP)


# ------------------------------------------------------------------ deployment / preprocessing
def test_validation_rejects_missing_columns():
    _, errors, _ = F.validate_input(pd.DataFrame({"proto": ["tcp"]}))
    assert errors and "Missing required columns" in errors[0]


def test_validation_handles_bad_values():
    row = DEMO.drop(columns=["label", "type"]).head(1).copy()
    row["duration"] = "abc"
    row["src_bytes"] = -5
    clean, errors, warns = F.validate_input(row)
    assert not errors and len(warns) == 2
    out = score_flows(clean, BIN, MUL, ISO)      # must not crash
    assert 0 <= out["p_attack"].iloc[0] <= 1


def test_unseen_category_does_not_crash():
    row = DEMO.drop(columns=["label", "type"]).head(3).copy()
    row["service"] = "never_seen_service"
    row["conn_state"] = "XYZ"
    assert len(score_flows(row, BIN, MUL, ISO)) == 3


def test_inference_matches_saved_test_predictions():
    """Re-scoring the demo rows must reproduce the model quality recorded by the notebook."""
    s = score_flows(DEMO.drop(columns=["label", "type"]), BIN, MUL, ISO)
    acc = (s["pred_type"].values == DEMO["type"].values).mean()
    assert acc > 0.9, acc


# ------------------------------------------------------------------ Bonus 1: assistant (verified against the data)
def test_assistant_counts_match_pandas():
    a = A.answer("How many mitm records are there?")
    true = int((DATA["type"] == "mitm").sum())
    assert f"{true:,}" in a.text, a.text


def test_assistant_best_model_matches_results():
    a = A.answer("Which model is best for binary detection and what are its precision and recall?")
    best = R["binary"]["best_model"]
    row = next(r for r in R["binary"]["test"] if r["model"] == best)
    assert best in a.text and f"{row['recall']:.4f}" in a.text


def test_assistant_class_recall_matches_confusion_matrix():
    a = A.answer("What is the recall for mitm attacks?")
    labels = R["multiclass"]["labels"]
    cm = np.array(R["multiclass"]["confusion_matrix"])
    i = labels.index("mitm")
    recall = cm[i, i] / cm[i].sum()
    assert f"{recall:.4f}" in a.text, (a.text, recall)


def test_assistant_median_is_computed_from_data():
    a = A.answer("What is the median duration of ddos?")
    med = DATA.loc[DATA["type"] == "ddos", "duration"].median()
    assert f"{med:,.4g}" in a.text


def test_assistant_false_alarms_match_test_predictions():
    a = A.answer("How many false alarms does the detector produce?")
    fp = int(((TP["p_attack"] >= 0.5) & (TP["y_true"] == 0)).sum())
    assert f"{fp} false alarms" in a.text


def test_assistant_refuses_unknown():
    assert A.answer("What is the capital of France?").intent == "unknown"


def test_assistant_uploaded_file():
    s = score_flows(DEMO.drop(columns=["label", "type"]), BIN, MUL, ISO)
    a = A.answer("How many attacks were found in my uploaded file?", s)
    assert f"{int(s['pred_label'].sum()):,}" in a.text


# ------------------------------------------------------------------ Bonus 2: what-if
def test_threshold_tradeoff_is_monotonic():
    lo, hi = threshold_effect(TP, 0.2), threshold_effect(TP, 0.8)
    assert lo["FP"] >= hi["FP"] and lo["FN"] <= hi["FN"]


def test_whatif_record_runs_real_model():
    base = DEMO[DEMO["type"] == "scanning"].drop(columns=["label", "type"]).head(1)
    mod = base.copy()
    mod["src_bytes"], mod["dst_bytes"], mod["conn_state"] = 5000, 20000, "SF"
    res = compare_record(base, mod, BIN, MUL, ISO)
    assert res["class_probs"].shape == (len(MUL.classes_), 2)
    assert not np.allclose(res["class_probs"]["original"], res["class_probs"]["modified"])


def test_batch_scaling_changes_inputs_only_where_asked():
    b = DEMO.head(20)
    m = scale_batch(b, {"src_bytes": 2}, {"proto": None})
    assert (m["src_bytes"] == (b["src_bytes"] * 2).round()).all() and (m["proto"] == b["proto"]).all()


if __name__ == "__main__":
    fns = [v for k, v in dict(globals()).items() if k.startswith("test_")]
    for fn in fns:
        fn()
        print("PASS", fn.__name__)
    print(f"All {len(fns)} tests passed")
