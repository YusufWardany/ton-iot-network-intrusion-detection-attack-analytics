"""Model performance: binary detector, threshold trade-off, model versions, leakage checks, PCA."""
from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go_
import streamlit as st

from src import ui
from src.whatif import threshold_effect
from views.common import top_bar


def versions_table(V):
    vb, vm = V["binary"], V["multiclass"]
    return pd.DataFrame([
        {"task": "binary", "version": "candidate — notebook/report", "config": vb["candidate_notebook"]["config"],
         "F1": vb["candidate_notebook"]["f1"], "FP": vb["candidate_notebook"]["FP"], "FN": vb["candidate_notebook"]["FN"],
         "used for": vb["candidate_notebook"]["used_for"]},
        {"task": "binary", "version": "deployed — this app", "config": vb["deployed_app"]["config"], "F1": vb["deployed_app"]["f1"],
         "FP": vb["deployed_app"]["FP"], "FN": vb["deployed_app"]["FN"], "used for": vb["deployed_app"]["used_for"]},
        {"task": "multiclass", "version": "candidate — notebook/report", "config": vm["candidate_notebook"]["name"],
         "F1": vm["candidate_notebook"]["macro_f1"], "FP": None, "FN": None, "used for": "macro-F1 (report Table 4)"},
        {"task": "multiclass", "version": "deployed — this app", "config": vm["deployed_app"]["config"],
         "F1": vm["deployed_app"]["macro_f1"], "FP": None, "FN": None, "used for": "macro-F1, this app"}])


def render(c):
    R, V = c.R, c.V
    top_bar(c, "Model performance", f"Held-out stratified test set · {len(c.tp):,} flows · binary detection")
    bm = R["binary"]["deployed_test_metrics"]
    ui.kpi_row([
        ui.kpi("F1 (deployed)", f"{bm['f1']:.4f}", sub="binary, threshold 0.50", status="good"),
        ui.kpi("Recall", f"{bm['recall']:.2%}", sub="attacks caught", status="good"),
        ui.kpi("Precision", f"{bm['precision']:.2%}", sub="flagged that are attacks", status="info"),
        ui.kpi("False-alarm rate", f"{bm['false_alarm_rate']:.2%}", sub="normal flows flagged", status="warning"),
        ui.kpi("Test flows", f"{len(c.tp):,}", sub="never seen in training", status="neutral")])
    t1, t2, t3, t4 = st.tabs(["Binary detection", "Threshold trade-off", "Leakage check", "PCA"])
    with t1:
        b = pd.DataFrame(R["binary"]["test"]).set_index("model")
        st.dataframe(b[["accuracy", "precision", "recall", "f1", "roc_auc", "pr_auc", "false_alarm_rate", "FP", "FN"]]
                     .sort_values("f1", ascending=False).style.format(precision=4), width="stretch")
        long = b[["precision", "recall", "f1", "pr_auc"]].drop(index="Dummy (baseline)", errors="ignore").reset_index().melt(id_vars="model", var_name="metric")
        fig = px.bar(long, x="value", y="model", color="metric", barmode="group", orientation="h",
                     color_discrete_sequence=[ui.BLUE, ui.ORANGE, ui.AQUA, ui.VIOLET], title="Test metrics (baseline omitted)",
                     range_x=[max(0, long["value"].min() - 0.05), 1.0])
        st.plotly_chart(ui.style(fig, 420), width="stretch")
        st.caption(f"Best model in the notebook: **{R['binary']['best_model']}** (tuned: {R['binary']['tuned_params']}). "
                   "The app deploys a lighter copy of it; both versions are compared below.")
        if V:
            with st.expander("Which model produced which number? (notebook candidate vs deployed app)", expanded=True):
                st.dataframe(versions_table(V), width="stretch", hide_index=True)
                ok = V["deployed_reproduces_saved_predictions"]
                st.caption(f"Re-scoring the test rows with the deployed files reproduces artifacts/test_predictions.csv.gz "
                           f"(max |Δp| = {ok['max_abs_diff_p_attack']}, identical types = {ok['pred_type_identical']}).")
    with t2:
        thr = c.threshold
        curve = pd.DataFrame([threshold_effect(c.tp, x) for x in np.round(np.arange(0.05, 0.96, 0.05), 2)])
        cur = threshold_effect(c.tp, thr)
        k = st.columns(4)
        k[0].metric("Recall at current threshold", f"{cur['recall']:.4f}")
        k[1].metric("Precision", f"{cur['precision']:.4f}")
        k[2].metric("False alarms (FP)", f"{cur['FP']:,}")
        k[3].metric("Missed attacks (FN)", f"{cur['FN']:,}")
        fig = go_.Figure()
        fig.add_scatter(x=curve["threshold"], y=curve["FP"], name="false alarms", line=dict(color=ui.BLUE, width=2))
        fig.add_scatter(x=curve["threshold"], y=curve["FN"], name="missed attacks", line=dict(color=ui.ORANGE, width=2))
        fig.add_vline(x=thr, line_dash="dash", line_color=ui.GREY, annotation_text=f"current {thr:.2f}")
        fig.update_layout(title="Errors on the test set vs decision threshold")
        st.plotly_chart(ui.style(fig, 360, "threshold", "flows"), width="stretch")
        st.dataframe(curve[["threshold", "precision", "recall", "f1", "FP", "FN"]].style.format(
            {"precision": "{:.4f}", "recall": "{:.4f}", "f1": "{:.4f}", "threshold": "{:.2f}"}), width="stretch", hide_index=True)
        st.caption("Change the threshold in the sidebar: every page (dashboard, scoring, replay) uses it.")
    with t3:
        st.write("Cross-validated macro-F1 when identifier columns are kept vs dropped (training split only):")
        st.dataframe(pd.DataFrame(R["ablation"]), width="stretch")
        ui.note("IP addresses / source ports identify lab machines, not behaviour. Keeping them inflates the score but would not "
                "generalise to another network, so they are excluded from all deployed models.", "info")
        if V:
            nd = V["near_duplicate_check"]
            st.markdown("**Near-duplicate check (inputs identical except IP/port/text)**")
            st.dataframe(pd.DataFrame([
                {"test subset": "identical model inputs also in train", "rows": nd["test_rows_with_identical_train_vector"],
                 "binary F1": nd["binary_seen"]["f1"], "false-alarm rate": nd["binary_seen"]["false_alarm_rate"],
                 "multiclass macro-F1": nd["multiclass_macro_f1_seen"]},
                {"test subset": "unseen model inputs", "rows": nd["test_rows_with_unseen_vector"],
                 "binary F1": nd["binary_unseen"]["f1"], "false-alarm rate": nd["binary_unseen"]["false_alarm_rate"],
                 "multiclass macro-F1": nd["multiclass_macro_f1_unseen"]}]), width="stretch", hide_index=True)
            st.caption("Near-duplicates barely inflate the binary result. The graduation handover uses a group-aware split that removes the overlap.")
    with t4:
        pca = pd.DataFrame(R["pca"]["comparison"])
        fig = px.bar(pca, x="representation", y="test macro-F1", color="model", barmode="group",
                     color_discrete_sequence=[ui.BLUE, ui.ORANGE], title="PCA vs original features (test macro-F1)")
        fig.update_yaxes(range=[max(0, pca["test macro-F1"].min() - 0.05), 1])
        st.plotly_chart(ui.style(fig, 400), width="stretch")
        st.dataframe(pca, width="stretch", hide_index=True)
