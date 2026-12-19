"""Recompute and document which model version produced which number (Issue 6). Writes artifacts/model_versions.json.

Nothing here is typed in by hand: every value is re-derived from the saved models, the saved test predictions,
the AIE323 split (reproduced exactly) and the notebook's project_results.json.
Run:  python scripts/verify_model_versions.py
"""
import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix, f1_score, precision_score, recall_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src import data_prep as D  # noqa: E402


def binm(y, p, t=0.5):
    pr = (p >= t).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pr, labels=[0, 1]).ravel()
    return {"rows": int(len(y)), "precision": round(precision_score(y, pr), 4), "recall": round(recall_score(y, pr), 4),
            "f1": round(f1_score(y, pr), 4), "false_alarm_rate": round(fp / (fp + tn), 4), "FP": int(fp), "FN": int(fn)}


def main():
    R = json.loads((ROOT / "artifacts/project_results.json").read_text())
    TP = pd.read_csv(ROOT / "artifacts/test_predictions.csv.gz")
    p = D.prepare()
    split, te = D.aie323_split(p.cleaned)
    X = p.cleaned.iloc[te].drop(columns=["row_id", "label", "type"])
    B = joblib.load(ROOT / "models/binary_model.joblib")
    M = joblib.load(ROOT / "models/multiclass_model.joblib")
    pb, pm = B.predict_proba(X)[:, 1], M.predict(X)
    assert (TP["type"].values == p.cleaned["type"].iloc[te].values).all(), "split reproduction failed"
    y = TP["y_true"].values
    cand_b = next(r for r in R["binary"]["test"] if r["model"] == R["binary"]["best_model"])
    cand_m = next(r for r in R["multiclass"]["test"] if r["model"] == R["multiclass"]["best_model"])
    bm, mm = B.named_steps["model"], M.named_steps["model"]
    h = D.model_input_hash(p.cleaned)
    seen = h.iloc[te].isin(set(h[split.values == "train"])).values
    out = {
        "test_rows": int(len(te)),
        "deployed_reproduces_saved_predictions": {
            "max_abs_diff_p_attack": float(np.abs(pb.round(5) - TP["p_attack"].values).max()),
            "pred_type_identical": bool((pm == TP["pred_type"].values).all())},
        "binary": {
            "candidate_notebook": {"name": R["binary"]["best_model"], "source": "notebook 01 §7 (project_results.json binary.test)",
                                   "config": "RandomForest 150 trees, max_depth=None", "used_for": "report Table 3, §7.3 threshold table, §11 error analysis",
                                   **{k: cand_b[k] for k in ("precision", "recall", "f1", "false_alarm_rate", "FP", "FN")}},
            "deployed_app": {"name": "compact copy of the candidate", "source": "models/binary_model.joblib + artifacts/test_predictions.csv.gz",
                             "config": f"RandomForest {bm.n_estimators} trees, max_depth={bm.max_depth}",
                             "used_for": "Streamlit app, What-If, assistant", **binm(y, pb)}},
        "multiclass": {
            "candidate_notebook": {"name": R["multiclass"]["best_model"], "macro_f1": cand_m["macro_f1"], "accuracy": cand_m["accuracy"],
                                   "mitm_recall": cand_m["mitm_recall"]},
            "deployed_app": {"config": f"RandomForest {mm.n_estimators} trees, max_depth={mm.max_depth}",
                             "macro_f1": round(f1_score(TP["type"], pm, average="macro"), 4),
                             "accuracy": round(float((TP["type"].values == pm).mean()), 4),
                             "mitm_recall": round(float(((pm == "mitm") & (TP["type"].values == "mitm")).sum() / (TP["type"] == "mitm").sum()), 4)}},
        "near_duplicate_check": {
            "note": "Test rows whose 33 model-input values also occur in train (differ only in IP/port/text). Deployed models.",
            "test_rows_with_identical_train_vector": int(seen.sum()),
            "test_rows_with_unseen_vector": int((~seen).sum()),
            "binary_seen": binm(y[seen], pb[seen]), "binary_unseen": binm(y[~seen], pb[~seen]),
            "multiclass_macro_f1_seen": round(f1_score(TP["type"].values[seen], pm[seen], average="macro"), 4),
            "multiclass_macro_f1_unseen": round(f1_score(TP["type"].values[~seen], pm[~seen], average="macro"), 4)},
    }
    (ROOT / "artifacts/model_versions.json").write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
