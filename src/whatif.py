"""What-If analysis helpers (Bonus Task 2). All functions run the REAL deployed models."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix, f1_score, precision_score, recall_score


def score_flows(df: pd.DataFrame, bin_model, mul_model, iso=None, threshold: float = 0.5) -> pd.DataFrame:
    """Score raw flows with the deployed pipelines. Returns a copy with prediction columns."""
    out = df.copy()
    p = bin_model.predict_proba(df)[:, 1]
    out["p_attack"] = p
    out["pred_label"] = (p >= threshold).astype(int)
    proba = mul_model.predict_proba(df)
    classes = mul_model.classes_
    out["pred_type"] = classes[proba.argmax(axis=1)]
    out["type_confidence"] = proba.max(axis=1)
    if iso is not None:
        s = -iso["pipe"].score_samples(df)
        out["anomaly_score"] = s
        out["anomaly_flag"] = (s >= iso["threshold"]).astype(int)
    return out


def compare_record(base: pd.DataFrame, modified: pd.DataFrame, bin_model, mul_model, iso=None) -> dict:
    """Original vs modified single flow: P(attack), class probabilities and anomaly score."""
    both = pd.concat([base, modified], ignore_index=True)
    pb = bin_model.predict_proba(both)[:, 1]
    pm = mul_model.predict_proba(both)
    probs = pd.DataFrame(pm.T, index=mul_model.classes_, columns=["original", "modified"])
    res = {"p_attack": pb, "class_probs": probs,
           "pred_type": [mul_model.classes_[i] for i in pm.argmax(axis=1)]}
    if iso is not None:
        s = -iso["pipe"].score_samples(both)
        res["anomaly_score"] = s
        res["anomaly_threshold"] = iso["threshold"]
    return res


def threshold_effect(test_preds: pd.DataFrame, threshold: float) -> dict:
    """Recompute binary test metrics for any decision threshold (uses saved test-set probabilities)."""
    y, p = test_preds["y_true"].values, test_preds["p_attack"].values
    pred = (p >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    per_type = (pd.DataFrame({"type": test_preds["type"], "flagged": pred})
                .groupby("type")["flagged"].mean().mul(100).round(2))
    return {"threshold": threshold, "precision": precision_score(y, pred, zero_division=0), "recall": recall_score(y, pred),
            "f1": f1_score(y, pred), "TP": int(tp), "FP": int(fp), "TN": int(tn), "FN": int(fn),
            "false_alarm_rate": fp / (fp + tn), "flag_rate_by_type": per_type}


def scale_batch(df: pd.DataFrame, factors: dict, overrides: dict | None = None) -> pd.DataFrame:
    """Return a modified copy of a batch: multiply numeric columns by factors and/or set categorical values."""
    out = df.copy()
    for col, f in factors.items():
        if col in out.columns and f != 1:
            out[col] = pd.to_numeric(out[col], errors="coerce") * f
            if col in ("src_bytes", "dst_bytes", "src_pkts", "dst_pkts", "src_ip_bytes", "dst_ip_bytes"):
                out[col] = out[col].round()
    for col, v in (overrides or {}).items():
        if v is not None and col in out.columns:
            out[col] = v
    return out


def keep_consistent(row: pd.Series) -> pd.Series:
    """After editing payload bytes / packets keep the IP-level byte counters plausible (>= payload + 20B header per pkt)."""
    r = row.copy()
    for side in ("src", "dst"):
        min_ip = r[f"{side}_bytes"] + 20 * r[f"{side}_pkts"]
        if r[f"{side}_ip_bytes"] < min_ip:
            r[f"{side}_ip_bytes"] = min_ip
        if r[f"{side}_pkts"] == 0 and r[f"{side}_bytes"] > 0:
            r[f"{side}_pkts"] = 1
    return r
