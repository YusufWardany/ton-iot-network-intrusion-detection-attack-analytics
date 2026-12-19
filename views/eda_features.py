"""EDA & features: dataset overview, data quality, the 12 EDA figure groups, feature importance & selection, insights."""
from __future__ import annotations

import pandas as pd
import plotly.express as px
import streamlit as st

from src import data_prep as D
from src import eda as E
from src import features as F
from src import ui
from src.ctx import eda_figures, load_prepared, load_raw
from views.common import md_html, top_bar


def render(c):
    R = c.R
    top_bar(c, "EDA & features", "TON_IoT network traffic · data quality · 12 EDA figure groups · features · insights")
    P = load_prepared()
    q, d, DATA = P.quality, R["dataset"], c.data
    tc = DATA["type"].value_counts()
    atk = tc.drop(index="normal", errors="ignore")
    st.caption(f"Source: **{D.SOURCE_NAME}** · sha256 `{P.source_sha256[:12]}…` · all values are computed from this file and "
               "from `artifacts/project_results.json`.")
    n_att, n_norm = int((DATA["label"] == 1).sum()), int((DATA["label"] == 0).sum())
    ui.kpi_row([
        ui.kpi("Original records", f"{q['source_rows']:,}", sub=f"{q['source_columns']} columns · Zeek logs", status="info"),
        ui.kpi("Cleaned records", f"{q['cleaned_rows']:,}", sub="exact duplicates removed", status="good"),
        ui.kpi("Duplicates removed", f"{q['exact_duplicate_rows_removed']:,}",
               sub=f"{q['exact_duplicate_rows_removed'] / q['source_rows']:.1%} of source", status="warning"),
        ui.kpi("Attack share", f"{n_att / len(DATA):.1%}", sub=f"normal : attack = 1 : {n_att / n_norm:.2f}", status="serious"),
        ui.kpi("Attack categories", int(len(atk)), sub="+ normal traffic", status="critical")])
    ui.kpi_row([
        ui.kpi("Model features", len(F.MODEL_FEATURES), unit="pre-encoding",
               sub=f"33 raw + {len(F.ENGINEERED_NUMERIC + F.ENGINEERED_FLAGS + F.ENGINEERED_CATEGORICAL)} engineered", status="info"),
        ui.kpi("Encoded columns", d["n_encoded_features"], sub="log1p · scaling · one-hot", status="info"),
        ui.kpi("Most frequent attack", atk.index[0], sub=f"{atk.iloc[0]:,} flows", status="serious"),
        ui.kpi("Least frequent attack", atk.index[-1], sub=f"{atk.iloc[-1]:,} flows · imbalance {q['imbalance_ratio_max_min']}×", status="warning"),
        ui.kpi("Real NaN cells", q["real_nan_cells"], sub=f"{len(q['dash_placeholder_pct'])} columns use '-' (structural)", status="good")])

    with st.expander("Data-quality analysis (missing values · duplicates · conflicts · outliers · imbalance)", icon=":material/cleaning_services:"):
        k = st.columns(5)
        k[0].metric("Real NaN cells", q["real_nan_cells"], f"{len(q['dash_placeholder_pct'])} columns use '-'", delta_color="off")
        k[1].metric("Exact duplicates", f"{q['exact_duplicate_rows_removed']:,}", f"{q['exact_duplicate_groups']:,} groups", delta_color="off")
        k[2].metric("Exact rows with conflicting labels", q["exact_conflicting_label_groups"])
        k[3].metric("Rows sharing model inputs", f"{q['model_input_duplicate_rows']:,}",
                    f"{q['model_input_conflicting_groups']} groups with >1 type", delta_color="off")
        k[4].metric("Class imbalance (max/min)", f"{q['imbalance_ratio_max_min']}×")
        st.markdown("**Outliers (IQR rule)** — kept on purpose: most are attacks; models use `log1p`.")
        st.dataframe(pd.DataFrame(q["outliers"]), width="stretch", hide_index=True)

    t_eda, t_feat, t_ins = st.tabs(["12 EDA figure groups", "Features: importance & selection", "Insights & attack profiles"])
    with t_eda:
        figs, facts = eda_figures()
        texts = E.interpretations(facts)

        def show(key, *fs):
            for fg in fs:
                st.plotly_chart(fg, width="stretch", key=f"eda_{key}_{id(fg)}")
            interp, sec = texts[key]
            ui.note(f"<b>Interpretation.</b> {md_html(interp)}", "info")
            ui.note(f"<b>Security significance.</b> {md_html(sec)}", "serious")

        tabs = st.tabs(["1 Missing '-'", "2 Targets", "3 Protocol", "4 Service", "5 Conn. state", "6 Duration", "7 Src IP bytes",
                        "8 Sent vs recv", "9 Ports", "10 Correlation", "11 Zero payload", "12 DNS"])
        with tabs[0]:
            show("fig1", figs["fig1"])
        with tabs[1]:
            a, b = st.columns([1, 2])
            a.plotly_chart(figs["fig2a"], width="stretch")
            b.plotly_chart(figs["fig2b"], width="stretch")
            show("fig2")
        for i, k in enumerate(["fig3", "fig4", "fig5", "fig6", "fig7", "fig8", "fig9", "fig10", "fig11", "fig12"], start=2):
            with tabs[i]:
                show(k, figs[k])
    with t_feat:
        task = st.radio("Model", ["multiclass", "binary"], horizontal=True, key="fi_task")
        imp = pd.Series(R["feature_importance"][task]).sort_values().tail(20)
        eng = set(F.ENGINEERED_NUMERIC + F.ENGINEERED_FLAGS + F.ENGINEERED_CATEGORICAL)
        fig = px.bar(x=imp.values, y=imp.index, orientation="h", title=f"Top-20 feature importance ({task} Random Forest)",
                     labels={"x": "importance", "y": ""})
        fig.update_traces(marker_color=[ui.AQUA if f in eng else ui.BLUE for f in imp.index])
        st.plotly_chart(ui.style(fig, 560), width="stretch")
        st.caption("Aqua = engineered feature (src/features.py) · blue = original TON_IoT field.")
        a, b = st.columns(2)
        with a:
            st.markdown("**Feature-selection comparison**")
            st.dataframe(pd.DataFrame(R["feature_selection"]), width="stretch", hide_index=True)
        with b:
            st.markdown("**Mutual information (top)**")
            mi = pd.Series(R["mutual_information_top"]).rename_axis("feature").reset_index(name="mutual information")
            st.dataframe(mi, width="stretch", hide_index=True)
            st.caption(f"Sequential forward selection kept: {', '.join(map(str, R['sfs_selected']))}")
    with t_ins:
        links = ["Fig 5 · feature importance", "Fig 9", "Fig 11", "Attack-type classifier ▸ confusion matrix",
                 "Attack-type classifier ▸ per-class recall", "Model performance ▸ threshold trade-off",
                 "Anomaly detection", "Model performance ▸ leakage check"]
        ui.insight_cards(list(zip(R.get("insights", []), links)))
        st.markdown("**Attack profiles (medians and dominant values per type)**")
        st.dataframe(pd.DataFrame(R["type_profile"]).set_index("type"), width="stretch")
