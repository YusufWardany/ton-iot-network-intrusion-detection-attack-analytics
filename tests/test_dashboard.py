"""Checks for the dashboard engine: explanations, alerts, live replay, PDF report, presets, sensitivity, scored-row lookup."""
import json
import sys
import tempfile
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.alerts import AlertStore  # noqa: E402
from src.explain import contributions, explain_text  # noqa: E402
from src.replay import ReplayState, step  # noqa: E402
from src.report import build_report, reference_summary  # noqa: E402
from src.scoring import read_scored_row, score_file  # noqa: E402
from src.whatif import sensitivity, type_presets  # noqa: E402

R = json.loads((ROOT / "artifacts/project_results.json").read_text())
S = json.loads((ROOT / "artifacts/dashboard_summary.json").read_text())
DEMO = pd.read_csv(ROOT / "artifacts/demo_flows.csv", low_memory=False)
BIN = joblib.load(ROOT / "models/binary_model.joblib")
MUL = joblib.load(ROOT / "models/multiclass_model.joblib")
ISO = joblib.load(ROOT / "models/isolation_forest.joblib")
X = DEMO.drop(columns=["label", "type"])


def test_explanation_adds_up_to_model_probability():
    row = X.iloc[[5]]
    for pipe, cls in ((BIN, 1), (MUL, None)):
        res = contributions(pipe, row, target_class=cls)
        p = pipe.predict_proba(row)[0]
        expected = p[1] if cls == 1 else p.max()
        assert abs(res["check"] - res["probability"]) < 1e-6
        assert abs(res["probability"] - expected) < 1e-6
        assert len(explain_text(res)) > 20


def test_alert_store_dedupes_and_only_acknowledges():
    st = AlertStore()
    hot = pd.DataFrame(S["hot"])
    assert st.add_frame(hot, "reference") == len(hot)
    assert st.add_frame(hot, "reference") == 0                    # same (source,row) never duplicated
    assert st.acknowledge([1, 2, 3]) == 3 and st.acknowledge([1]) == 0
    assert st.unacknowledged() == len(hot) - 3
    assert len(st.frame()) == len(hot)                            # nothing deleted


def test_replay_step_scores_real_rows_in_order():
    data = DEMO.copy()
    stt = ReplayState()
    models = (BIN, MUL, ISO)
    b1 = step(stt, data, 50, models)
    b2 = step(stt, data, 50, models)
    assert stt.position == 100 and stt.tick == 2 and stt.totals["flows"] == 100
    assert list(b2["row_number"])[:2] == [50, 51]
    assert stt.totals["attacks"] == int(b1["pred_label"].sum() + b2["pred_label"].sum())
    stt.position = len(data)
    assert step(stt, data, 50, models) is None and not stt.running


def test_pdf_report_builds():
    pdf = build_report(R, reference_summary(S), AlertStore().frame(), 0.5)
    assert pdf[:4] == b"%PDF" and len(pdf) > 3000


def test_presets_come_from_real_data_and_are_scored():
    data = pd.concat([DEMO] * 3, ignore_index=True)
    pr = type_presets(data)
    assert set(k.replace("Typical ", "") for k in pr) == set(DEMO["type"].unique())
    for p in pr.values():
        assert 0 < p["support"] <= p["of"]
        assert BIN.predict_proba(p["row"]).shape == (1, 2)


def test_sensitivity_sweep_keeps_other_fields():
    base = X.iloc[[0]]
    vals = [0, 100, 10_000]
    out = sensitivity(base, "src_bytes", vals, BIN, MUL, ISO)
    assert list(out["src_bytes"]) == vals and out["p_attack"].between(0, 1).all() and "anomaly_score" in out


def test_read_scored_row_matches_index():
    with tempfile.TemporaryDirectory() as tmp:
        res = score_file(ROOT / "artifacts/demo_flows.csv", "demo_flows.csv", BIN, MUL, ISO, tmp, chunksize=200)
        assert res.iso_threshold == ISO["threshold"]
        r = read_scored_row(res.csv_path, 321)
        assert int(r["row_number"]) == 321
        assert abs(float(r["p_attack"]) - float(res.index.loc[res.index["row_number"] == 321, "p_attack"].iloc[0])) < 1e-9
        assert r["type"] == DEMO.loc[321, "type"]


def test_anomaly_settings_table_matches_saved_results():
    saved = {r["threshold = pct of normal scores"]: r for r in R["isolation_forest_thresholds"]}
    for pct, r in saved.items():
        m = S["iso_test_metrics"][str(pct)]
        assert abs(m["recall"] - r["recall"]) < 1e-3 and abs(m["false_alarm_rate"] - r["false_alarm_rate"]) < 1e-3
    assert abs(S["iso_percentiles"]["90"] - ISO["threshold"]) < 1e-9


if __name__ == "__main__":
    import pytest
    sys.exit(pytest.main([__file__, "-q"]))
