"""Explain one prediction of a deployed Random-Forest pipeline ("why was this flow flagged?").

Method: decision-path decomposition (the 'treeinterpreter' idea, implemented directly on sklearn trees).
For every tree, follow the flow from the root to its leaf; each split moves the class probability from the
parent node's value to the child's value, and that change is credited to the feature used by the split.
Averaging over all trees gives, exactly:

    P(class | flow) = bias (training class share at the roots) + Σ feature contributions

Encoded one-hot columns are folded back to their original feature (e.g. conn_state_REJ → conn_state).
No new model is trained; this reads the saved pipeline.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from src import features as F


def _encoded_to_feature(names) -> list[str]:
    out = []
    feats = sorted(F.MODEL_FEATURES, key=len, reverse=True)      # longest first (src_bytes_per_pkt before src_bytes)
    for n in names:
        out.append(next((f for f in feats if n == f or n.startswith(f + "_")), n))
    return out


def contributions(pipe, row: pd.DataFrame, target_class=None) -> dict:
    """row: one raw flow (the 33 input columns, extra columns ignored).
    Returns {class, probability, bias, table (feature, value, contribution), check}."""
    Xenc = pipe.named_steps["pre"].transform(pipe.named_steps["features"].transform(row))
    Xenc = np.asarray(Xenc, dtype=np.float32)
    rf = pipe.named_steps["model"]
    classes = list(rf.classes_)
    proba = rf.predict_proba(Xenc)[0]
    k = int(np.argmax(proba)) if target_class is None else classes.index(target_class)
    n_feat = Xenc.shape[1]
    contrib = np.zeros(n_feat)
    bias = 0.0
    for est in rf.estimators_:
        t = est.tree_
        val = t.value[:, 0, :]
        val = val / val.sum(axis=1, keepdims=True)                 # node class distribution
        path = est.decision_path(Xenc).indices                     # node ids from root to leaf
        bias += val[path[0], k]
        for parent, child in zip(path[:-1], path[1:]):
            contrib[t.feature[parent]] += val[child, k] - val[parent, k]
    contrib /= len(rf.estimators_)
    bias /= len(rf.estimators_)
    enc_names = list(pipe.named_steps["pre"].get_feature_names_out())
    df = pd.DataFrame({"encoded": enc_names, "feature": _encoded_to_feature(enc_names), "contribution": contrib})
    agg = df.groupby("feature", as_index=False)["contribution"].sum()
    built = pipe.named_steps["features"].transform(row).iloc[0]
    agg["value"] = agg["feature"].map(lambda f: built.get(f, ""))
    agg["abs"] = agg["contribution"].abs()
    agg = agg.sort_values("abs", ascending=False).drop(columns="abs").reset_index(drop=True)
    return {"class": classes[k], "probability": float(proba[k]), "bias": float(bias), "table": agg,
            "check": float(bias + contrib.sum())}


def explain_text(res: dict, top: int = 4) -> str:
    """One readable sentence from a contributions() result."""
    t = res["table"]
    up = t[t["contribution"] > 0].head(top)
    down = t[t["contribution"] < 0].head(2)
    fmt = lambda r: f"`{r.feature}` = {r.value if not isinstance(r.value, float) else round(r.value, 3)} ({r.contribution:+.3f})"
    s = (f"P({res['class']}) = {res['probability']:.3f}, starting from a base rate of {res['bias']:.3f}. "
         f"Pushed up by " + ", ".join(fmt(r) for r in up.itertuples()) + ".")
    if len(down):
        s += " Pulled down by " + ", ".join(fmt(r) for r in down.itertuples()) + "."
    return s
