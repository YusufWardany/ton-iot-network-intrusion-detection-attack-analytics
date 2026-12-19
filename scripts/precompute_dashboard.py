"""Reference scoring of the bundled source file for the Overview dashboard → artifacts/dashboard_summary.json.

The dashboard shows these numbers until the user scores their own file (then it switches to that result).
Everything is produced by the deployed models via src/scoring.py — re-run after re-training:
    python scripts/precompute_dashboard.py
"""
import json
import sys
import tempfile
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src import data_prep as D  # noqa: E402
from src.scoring import score_file  # noqa: E402

N_WINDOWS = 48


def main():
    B, M, I = (joblib.load(ROOT / f"models/{n}.joblib") for n in ("binary_model", "multiclass_model", "isolation_forest"))
    with tempfile.TemporaryDirectory() as tmp:
        r = score_file(D.DEFAULT_SOURCE, D.DEFAULT_SOURCE.name, B, M, I, tmp, threshold=0.5, chunksize=25_000)
        idx = r.index
    edges = np.linspace(0, len(idx), N_WINDOWS + 1).astype(int)
    windows = []
    for i in range(N_WINDOWS):
        w = idx.iloc[edges[i]:edges[i + 1]]
        windows.append({"start": int(edges[i]), "end": int(edges[i + 1]), "flows": int(len(w)),
                        "attacks": int((w["p_attack"] >= 0.5).sum()), "anomalies": int(w["anomaly_flag"].sum()),
                        "true_type": str(w["type"].value_counts().index[0])})
    # Isolation-Forest alarm thresholds for each percentile of NORMAL training traffic (Settings page)
    P = D.prepare()
    split, _ = D.aie323_split(P.cleaned)
    normal_train = P.cleaned[(split.values == "train") & (P.cleaned["label"].values == 0)].drop(columns=["row_id", "label", "type"])
    ns = -I["pipe"].score_samples(normal_train)
    iso_pct = {str(p): float(np.percentile(ns, p)) for p in (80, 85, 90, 95, 97, 99)}
    # held-out test metrics of the anomaly flag at each percentile (Settings page trade-off table)
    test = P.cleaned[split.values == "test"]
    ts = -I["pipe"].score_samples(test.drop(columns=["row_id", "label", "type"]))
    y = test["label"].values
    iso_test = {}
    for k, t in iso_pct.items():
        f = ts >= t
        tp, fp = int((f & (y == 1)).sum()), int((f & (y == 0)).sum())
        iso_test[k] = {"threshold": round(t, 4), "recall": round(tp / max(1, (y == 1).sum()), 4),
                       "precision": round(tp / max(1, tp + fp), 4), "false_alarm_rate": round(fp / max(1, (y == 0).sum()), 4),
                       "flagged_pct": round(f.mean() * 100, 2)}
    hot = r.hot.copy()
    out = {
        "source": D.DEFAULT_SOURCE.name, "source_sha256": D.sha256_file(D.DEFAULT_SOURCE), "threshold": 0.5,
        "rows": r.total_rows, "scored": r.scored_rows, "failed": r.failed_rows, "seconds": round(r.seconds, 1), "chunks": r.n_chunks,
        "counts": r.counts(), "risk": {k: int(v) for k, v in r.risk_distribution().items()},
        "pred_types": {k: int(v) for k, v in r.type_distribution().items()},
        "windows": windows,
        "iso_percentiles": iso_pct, "iso_test_metrics": iso_test, "test_rows": int(len(test)), "iso_normal_train_rows": int(len(normal_train)),
        "hot": hot[["row_number", "src_ip", "dst_ip", "proto", "service", "conn_state", "dst_port", "src_bytes", "dst_bytes",
                    "p_attack", "anomaly_score", "risk_level", "pred_type", "type"]].to_dict(orient="records"),
    }
    (ROOT / "artifacts/dashboard_summary.json").write_text(json.dumps(out, indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o)))
    print({k: out[k] for k in ("rows", "scored", "counts", "risk")}, len(out["hot"]), "hot flows")


if __name__ == "__main__":
    main()
