"""Anomaly detection: Isolation Forest trained on normal traffic only, threshold trade-off, DBSCAN."""
from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go_
import streamlit as st

from src import ui
from src.ctx import go
from views.common import top_bar


def render(c):
    R, S = c.R, c.S
    top_bar(c, "Anomaly detection", "Isolation Forest trained on normal traffic only — finds flows that look unusual, without labels")
    cur = S["iso_test_metrics"][c.ano_pct]
    ui.kpi_row([
        ui.kpi("Current setting", f"p{c.ano_pct}", sub=f"threshold {c.iso['threshold']:.4f}", status="info"),
        ui.kpi("Recall (test)", f"{cur['recall']:.2%}", sub="attacks flagged as anomalous", status="good" if cur["recall"] > 0.8 else "serious"),
        ui.kpi("Precision (test)", f"{cur['precision']:.2%}", sub="anomalies that are attacks", status="info"),
        ui.kpi("False-alarm rate", f"{cur['false_alarm_rate']:.2%}", sub="normal flows flagged", status="warning"),
        ui.kpi("Normal training flows", f"{S['iso_normal_train_rows']:,}", sub="used to set the threshold", status="neutral")])
    t1, t2, t3 = st.tabs(["Threshold trade-off", "Detection per attack type", "DBSCAN clustering"])
    with t1:
        tm = pd.DataFrame(S["iso_test_metrics"]).T.rename_axis("percentile").reset_index()
        tm["percentile"] = "p" + tm["percentile"]
        fig = go_.Figure()
        fig.add_scatter(x=tm["percentile"], y=tm["recall"], name="recall", line=dict(color=ui.ORANGE, width=2), mode="lines+markers")
        fig.add_scatter(x=tm["percentile"], y=tm["false_alarm_rate"], name="false-alarm rate", line=dict(color=ui.BLUE, width=2),
                        mode="lines+markers")
        fig.update_layout(title="Held-out test set: recall vs false alarms for each anomaly threshold")
        st.plotly_chart(ui.style(fig, 360, "threshold = percentile of normal training scores", "rate"), width="stretch")
        st.dataframe(tm, width="stretch", hide_index=True)
        ui.note("Above p90 the recall collapses: most attack flows score just above the 90th percentile of normal traffic. "
                "That is why p90 is the deployed default.", "info")
        st.button("Change the anomaly threshold in Settings", icon=":material/settings:", on_click=go, args=("Settings",))
        res = c.score_res
        if res is not None:
            s = res.index["anomaly_score"].dropna().values
            fig = px.histogram(x=s, nbins=60, title=f"Anomaly scores in your file ({res.file_name})", color_discrete_sequence=[ui.BLUE])
            fig.add_vline(x=c.iso["threshold"], line_dash="dash", line_color=ui.ORANGE, annotation_text=f"p{c.ano_pct}")
            st.plotly_chart(ui.style(fig, 320, "anomaly score", "flows"), width="stretch")
            if res.iso_threshold != c.iso["threshold"]:
                st.caption("This file was scored with a different anomaly setting; re-score it to apply the current one.")
    with t2:
        det = pd.Series(R["isolation_forest"]["detection_rate_by_type_pct"]).reindex(c.type_order)
        fig = px.bar(x=det.index, y=det.values, color=det.index, color_discrete_map={t: ui.type_color(t) for t in det.index},
                     title="% flagged as anomalous per true type (deployed p90 threshold, test set)", labels={"x": "", "y": "% flagged"})
        st.plotly_chart(ui.style(fig, 380).update_layout(showlegend=False), width="stretch")
        st.json(R["isolation_forest"]["metrics"], expanded=False)
    with t3:
        d = R["dbscan"]
        k = st.columns(4)
        k[0].metric("Clusters", d["n_clusters"])
        k[1].metric("Noise points", f"{d['noise_pct']}%")
        k[2].metric("Weighted purity", f"{d['weighted_purity']:.3f}")
        k[3].metric("Attack share in noise", f"{d['attack_share_in_noise_pct']}%")
        st.caption(f"DBSCAN with eps = {d['eps']} and min_samples = {d['min_samples']} on the scaled features (notebook 01). "
                   "Purity = share of each cluster's majority type, weighted by cluster size.")
