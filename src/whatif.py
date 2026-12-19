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
        if r[f"{side}_pkts"] == 0 and r[f"{side}_bytes"] > 0:      # payload needs at least one packet (fix pkts FIRST)
            r[f"{side}_pkts"] = 1
        min_ip = r[f"{side}_bytes"] + 20 * r[f"{side}_pkts"]
        if r[f"{side}_ip_bytes"] < min_ip:
            r[f"{side}_ip_bytes"] = min_ip
    return r


# ----------------------------------------------------------------------------- consistency validation
NO_REPLY_STATES = {"S0", "REJ", "SH", "OTH"}   # Zeek states where the responder sends no payload in a normal capture


def consistency_report(original: pd.Series, modified: pd.Series) -> tuple[pd.Series, list[tuple[str, str]]]:
    """Make an edited flow physically plausible and explain every adjustment / remaining inconsistency.
    Returns (adjusted row, [(level, message)]) with level in {'adjusted', 'warning'}."""
    r = modified.copy()
    notes = []
    for c in ("duration", "src_bytes", "dst_bytes", "src_pkts", "dst_pkts", "src_ip_bytes", "dst_ip_bytes"):
        if pd.notna(r[c]) and r[c] < 0:
            notes.append(("adjusted", f"{c} was negative → set to 0"))
            r[c] = 0
    before = r.copy()
    r = keep_consistent(r)
    for c in ("src_pkts", "dst_pkts", "src_ip_bytes", "dst_ip_bytes"):
        if r[c] != before[c]:
            notes.append(("adjusted", f"{c} {before[c]:,.0f} → {r[c]:,.0f} (IP bytes must cover payload + ≥20 B header per packet; "
                                      "payload needs ≥1 packet)"))
    if r["conn_state"] in NO_REPLY_STATES and r["dst_bytes"] > 0:
        notes.append(("warning", f"conn_state {r['conn_state']} normally has no reply payload, but dst_bytes = {r['dst_bytes']:,.0f}"))
    if r["proto"] == "icmp" and str(r["service"]) not in ("-", "none"):
        notes.append(("warning", f"ICMP has no application service, but service = {r['service']}"))
    if r["proto"] == "udp" and r["conn_state"] in ("REJ", "S1", "SF") and r["service"] != "dns":
        notes.append(("warning", f"conn_state {r['conn_state']} is a TCP handshake state but proto = udp"))
    if r["duration"] == 0 and (r["src_pkts"] + r["dst_pkts"]) > 2:
        notes.append(("warning", "duration 0 s with more than 2 packets is unusual"))
    return r, notes


def comparison_table(base: pd.Series, mod: pd.Series, res: dict, cols) -> pd.DataFrame:
    rows = [{"field": c, "original": base[c], "modified": mod[c], "changed": "✱" if str(base[c]) != str(mod[c]) else ""}
            for c in cols]
    rows += [{"field": "P(attack)", "original": round(float(res["p_attack"][0]), 4), "modified": round(float(res["p_attack"][1]), 4),
              "changed": "✱" if abs(res["p_attack"][1] - res["p_attack"][0]) > 1e-9 else ""},
             {"field": "predicted type", "original": res["pred_type"][0], "modified": res["pred_type"][1],
              "changed": "✱" if res["pred_type"][0] != res["pred_type"][1] else ""}]
    if "anomaly_score" in res:
        rows.append({"field": "anomaly score", "original": round(float(res["anomaly_score"][0]), 4),
                     "modified": round(float(res["anomaly_score"][1]), 4), "changed": ""})
    t = pd.DataFrame(rows)
    t["original"], t["modified"] = t["original"].astype(str), t["modified"].astype(str)
    return t


# ----------------------------------------------------------------------------- presets & sensitivity
NUMERIC_EDIT = ["duration", "src_bytes", "dst_bytes", "src_pkts", "dst_pkts", "src_ip_bytes", "dst_ip_bytes", "dst_port"]


def type_presets(data: pd.DataFrame) -> dict:
    """One 'typical flow' per attack type, built from the REAL data: the most common (proto, service, conn_state)
    of that type, its most frequent destination port, and the median volumes of those flows."""
    out = {}
    for t, g in data.groupby("type"):
        key = g.groupby(["proto", "service", "conn_state"]).size().idxmax()
        sub = g[(g["proto"] == key[0]) & (g["service"] == key[1]) & (g["conn_state"] == key[2])]
        port = sub["dst_port"].mode().iloc[0]
        row = sub[sub["dst_port"] == port].iloc[[0]].drop(columns=[c for c in ("label", "type") if c in sub.columns]).copy()
        for c in ("duration", "src_bytes", "dst_bytes", "src_pkts", "dst_pkts", "src_ip_bytes", "dst_ip_bytes"):
            v = sub[c].median()
            row[c] = round(float(v), 6) if c == "duration" else int(round(v))
        out[f"Typical {t}"] = {"row": row.reset_index(drop=True), "support": int(len(sub)), "of": int(len(g))}
    return out


def sensitivity(base: pd.DataFrame, feature: str, values, bin_model, mul_model, iso=None) -> pd.DataFrame:
    """Sweep ONE numeric feature over `values` keeping everything else fixed (real model calls, one batch)."""
    rows = pd.concat([base] * len(values), ignore_index=True)
    rows[feature] = list(values)
    if feature in ("src_bytes", "dst_bytes", "src_pkts", "dst_pkts"):
        rows = rows.apply(keep_consistent, axis=1)
    pb = bin_model.predict_proba(rows)[:, 1]
    pm = mul_model.predict_proba(rows)
    out = pd.DataFrame({feature: list(values), "p_attack": pb, "pred_type": mul_model.classes_[pm.argmax(axis=1)],
                        "type_confidence": pm.max(axis=1)})
    if iso is not None:
        out["anomaly_score"] = -iso["pipe"].score_samples(rows)
    return out
