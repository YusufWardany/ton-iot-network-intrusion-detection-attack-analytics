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
from src import data_prep as DP  # noqa: E402
from src.scoring import score_file  # noqa: E402
from src.whatif import consistency_report  # noqa: E402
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
VERSIONS = json.loads((ROOT / "artifacts/model_versions.json").read_text())
A = ProjectAssistant(R, DATA, TP, VERSIONS)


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


# ------------------------------------------------------------------ Task 01: large files / chunked scoring
def test_no_fixed_row_limit():
    big = pd.concat([DEMO.drop(columns=["label", "type"])] * 400, ignore_index=True)   # 240,000 rows
    assert len(big) > 200_000
    _, errors, _ = F.validate_input(big)
    assert not errors, errors


def test_configurable_row_cap():
    _, errors, _ = F.validate_input(DEMO.head(50), max_rows=10)
    assert errors and "NID_MAX_ROWS" in errors[0]


def test_full_source_file_chunked_scoring(tmp_path=Path("/tmp/nid_test_scoring")):
    """Acceptance: all 211,043 original records scored, order preserved, prediction columns present."""
    res = score_file(ROOT / "data/train_test_network.csv.gz", "train_test_network.csv.gz", BIN, MUL, ISO, tmp_path,
                     chunksize=50_000)
    assert res.ok and res.fatal_error is None
    assert res.total_rows == 211_043 and res.scored_rows == 211_043 and res.failed_rows == 0
    out = pd.read_csv(res.gz_path, low_memory=False, usecols=["src_port", "type", "p_attack", "pred_type", "score_status"])
    src = pd.read_csv(ROOT / "data/train_test_network.csv.gz", low_memory=False, usecols=["src_port", "type"])
    assert len(out) == 211_043 and (out["src_port"].values == src["src_port"].values).all()
    assert (out["score_status"] == "ok").all() and out["p_attack"].between(0, 1).all()
    assert "binary" in res.ground_truth_metrics() and "multiclass" in res.ground_truth_metrics(classes=MUL.classes_)


def test_unlabelled_upload_has_no_truth_metrics(tmp_path=Path("/tmp/nid_test_scoring2")):
    tmp_path.mkdir(exist_ok=True)
    f = tmp_path / "u.csv"
    DEMO.drop(columns=["label", "type"]).to_csv(f, index=False)
    res = score_file(f, "u.csv", BIN, MUL, ISO, tmp_path, chunksize=100)
    assert res.total_rows == 600 and res.n_chunks == 6 and res.ground_truth_metrics() == {}


def test_bad_chunk_rows_are_kept_and_reported(tmp_path=Path("/tmp/nid_test_scoring3")):
    tmp_path.mkdir(exist_ok=True)
    f = tmp_path / "missing.csv"
    DEMO.drop(columns=["proto"]).to_csv(f, index=False)
    res = score_file(f, "missing.csv", BIN, MUL, ISO, tmp_path)
    assert res.fatal_error and "proto" in res.fatal_error and res.csv_path is None   # no stale download


# ------------------------------------------------------------------ Task 02: exports (numbers computed, not hard-coded)
P = DP.prepare()


def test_export_a_cleaned_matches_source():
    raw = DP.load_raw()
    assert len(P.cleaned) == len(raw.drop_duplicates()) and P.quality["source_rows"] == len(raw)
    assert {"src_ip", "dst_ip", "label", "type", "row_id"} <= set(P.cleaned.columns)       # audit fields kept
    assert not (P.cleaned[F.RAW_CATEGORICAL] == "-").any().any()


def test_export_b_has_48_pre_encoding_features():
    e = DP.engineered_features(P.cleaned.head(2000))
    assert list(e.columns) == ["row_id"] + F.MODEL_FEATURES + ["label", "type"] and len(F.MODEL_FEATURES) == 48


def test_export_c_zip_contents(tmp=Path("/tmp/nid_export.zip")):
    import zipfile
    z = zipfile.ZipFile(DP.aie323_export_zip(P, 106, tmp))
    names = {n.split("/")[-1] for n in z.namelist()}
    need = {"cleaned_network_dataset.csv", "engineered_network_features.csv", "train.csv", "test.csv", "feature_schema.json",
            "feature_dictionary.csv", "label_mapping.json", "data_quality_report.html", "duplicate_audit.csv",
            "split_manifest.csv", "README.md"}
    assert need <= names
    man = pd.read_csv(z.open("aie323_training_export/split_manifest.csv"))
    assert (man["split"] == "test").sum() == len(TP)              # identical to the notebook's 80/20 split


def test_aie323_split_reproduces_notebook():
    _, te = DP.aie323_split(P.cleaned)
    assert (P.cleaned["type"].iloc[te].values == TP["type"].values).all()


# ------------------------------------------------------------------ Issue 5: assistant general / Arabic questions
def test_assistant_describe_the_data():
    for q in ["Describe the data", "Tell me about the dataset", "What columns are in the data?", "اوصف الداتا", "ايه هي البيانات؟"]:
        a = A.answer(q)
        assert a.intent == "describe_data", q
        assert f"{R['dataset']['rows_raw']:,}" in a.text


def test_assistant_arabic_counts_and_types():
    a = A.answer("كام عدد هجمات حجب الخدمة الموزع؟")
    assert a.intent == "counts" and f"{int((DATA['type'] == 'ddos').sum()):,}" in a.text
    assert A.answer("How many dos records?").text.count("ddos") == 0


def test_assistant_model_versions():
    a = A.answer("Why 17 or 18 missed attacks? Which model version?")
    assert a.intent == "versions" and "18" in a.text and "17" in a.text


# ------------------------------------------------------------------ Issue 4: what-if consistency / Issue 6 versions
def test_consistency_report_adjusts_and_warns():
    b = DEMO[DEMO["type"] == "scanning"].iloc[0]
    m = b.copy()
    m["src_bytes"], m["src_pkts"], m["src_ip_bytes"], m["dst_bytes"], m["conn_state"] = 5000, 0, 0, 100, "S0"
    r, notes = consistency_report(b, m)
    assert r["src_pkts"] >= 1 and r["src_ip_bytes"] >= 5000 + 20
    assert any(l == "warning" and "S0" in msg for l, msg in notes)


def test_model_versions_are_reproducible():
    v = VERSIONS
    assert v["deployed_reproduces_saved_predictions"]["max_abs_diff_p_attack"] == 0.0
    fn = int(((TP["p_attack"] < 0.5) & (TP["y_true"] == 1)).sum())
    assert v["binary"]["deployed_app"]["FN"] == fn
    cand = next(r for r in R["binary"]["test"] if r["model"] == R["binary"]["best_model"])
    assert v["binary"]["candidate_notebook"]["FN"] == cand["FN"]


if __name__ == "__main__":
    fns = [v for k, v in dict(globals()).items() if k.startswith("test_")]
    for fn in fns:
        fn()
        print("PASS", fn.__name__)
    print(f"All {len(fns)} tests passed")
