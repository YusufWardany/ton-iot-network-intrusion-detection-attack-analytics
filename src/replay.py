"""Live traffic replay: stream real flows through the deployed models tick by tick.

The TON_IoT file has no timestamps, so this is a SIMULATION of live traffic: flows are taken in order
(source-file order, or the shuffled held-out test set) at a chosen speed and scored with the real models
on every tick. All numbers shown during a replay come from those predictions.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from src import features as F
from src.scoring import risk_levels
from src.whatif import score_flows

KEEP = ["src_ip", "dst_ip", "proto", "service", "conn_state", "dst_port", "src_bytes", "dst_bytes"]


@dataclass
class ReplayState:
    source: str = "Source file (original order)"
    position: int = 0
    tick: int = 0
    running: bool = False
    history: list = field(default_factory=list)      # per tick: {tick, flows, attacks, anomalies, critical, top_type}
    feed: list = field(default_factory=list)          # recent high-risk flows (newest first)
    totals: dict = field(default_factory=lambda: {"flows": 0, "attacks": 0, "anomalies": 0, "critical": 0})
    type_counts: dict = field(default_factory=dict)


def step(state: ReplayState, data: pd.DataFrame, n: int, models, threshold: float = 0.5, feed_max: int = 40):
    """Score the next n flows of `data` (raw rows incl. optional label/type) and update the state.
    Returns the scored batch (DataFrame) or None when the end of the data is reached."""
    bin_model, mul_model, iso = models
    if state.position >= len(data):
        state.running = False
        return None
    batch = data.iloc[state.position: state.position + n]
    start = state.position
    state.position += len(batch)
    state.tick += 1
    inputs = batch.drop(columns=[c for c in (F.TARGET_BINARY, F.TARGET_MULTI) if c in batch.columns])
    s = score_flows(inputs, bin_model, mul_model, iso, threshold)
    s["risk_level"] = risk_levels(s["p_attack"].values, s["anomaly_flag"].values, threshold)
    s["row_number"] = np.arange(start, start + len(batch))
    if F.TARGET_MULTI in batch.columns:
        s["type"] = batch[F.TARGET_MULTI].values
    att = s[s["pred_label"] == 1]
    rec = {"tick": state.tick, "flows": len(s), "attacks": int(len(att)), "anomalies": int(s["anomaly_flag"].sum()),
           "critical": int((s["risk_level"] == "Critical").sum()),
           "top_type": att["pred_type"].value_counts().index[0] if len(att) else "normal"}
    state.history.append(rec)
    for k in ("flows", "attacks", "anomalies", "critical"):
        state.totals[k] += rec[k]
    for t, c in att["pred_type"].value_counts().items():
        state.type_counts[t] = state.type_counts.get(t, 0) + int(c)
    hot = s[s["risk_level"].isin(["Critical", "High"])].sort_values("p_attack", ascending=False).head(3)
    for _, r in hot.iterrows():
        state.feed.insert(0, {**{k: r.get(k, "") for k in KEEP}, "row_number": int(r["row_number"]), "tick": state.tick,
                              "risk_level": r["risk_level"], "pred_type": r["pred_type"], "p_attack": float(r["p_attack"]),
                              "anomaly_score": float(r["anomaly_score"]), "type": r.get("type", "")})
    del state.feed[feed_max:]
    return s
