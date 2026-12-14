"""Network-Security Dashboard — AIE323 Data Mining Final Project (Project 4).

Run locally:  streamlit run app.py
"""
from __future__ import annotations

import json
import os
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from src import features as F
from src.assistant import SUGGESTED_QUESTIONS, ProjectAssistant, llm_rephrase
from src.whatif import compare_record, keep_consistent, scale_batch, score_flows, threshold_effect

ROOT = Path(__file__).parent
BLUE, ORANGE, AQUA, YELLOW, MAGENTA, GREEN, VIOLET, RED = (
    "#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647")
GREY = "#9c9c9c"

st.set_page_config(page_title="IoT Network Intrusion Detection", page_icon="🛡️", layout="wide")


# ----------------------------------------------------------------------------- loading (cached)
@st.cache_resource(show_spinner="Loading trained models…")
def load_models():
    b = joblib.load(ROOT / "models/binary_model.joblib")
    m = joblib.load(ROOT / "models/multiclass_model.joblib")
    i = joblib.load(ROOT / "models/isolation_forest.joblib")
    return b, m, i


@st.cache_data(show_spinner="Loading dataset…")
def load_data():
    p = ROOT / "data/train_test_network.csv.gz"
    if not p.exists():
        p = ROOT / "data/train_test_network.csv"
    df = pd.read_csv(p, low_memory=False)
    df.columns = [c.replace("﻿", "").strip() for c in df.columns]
    df = df.drop_duplicates().reset_index(drop=True)
    return df


@st.cache_data
def load_results():
    with open(ROOT / "artifacts/project_results.json") as f:
        return json.load(f)


@st.cache_data
def load_test_preds():
    return pd.read_csv(ROOT / "artifacts/test_predictions.csv.gz")


@st.cache_data
def load_demo():
    return pd.read_csv(ROOT / "artifacts/demo_flows.csv", low_memory=False)


def style(fig, h=360):
    fig.update_layout(height=h, margin=dict(l=10, r=10, t=40, b=10), plot_bgcolor="rgba(0,0,0,0)",
                      paper_bgcolor="rgba(0,0,0,0)", font=dict(size=12), legend_title_text="",
                      hoverlabel=dict(bgcolor="white"))
    fig.update_xaxes(showgrid=False, linecolor="#cccccc")
    fig.update_yaxes(gridcolor="rgba(150,150,150,0.2)", zeroline=False)
    return fig


def type_color(t):
    return BLUE if t == "normal" else ORANGE


try:
    bin_model, mul_model, iso = load_models()
    R = load_results()
    DATA = load_data()
    TP = load_test_preds()
    DEMO = load_demo()
except FileNotFoundError as e:
    st.error(f"Required file missing: {e}. Run the notebook first to create models/ and artifacts/.")
    st.stop()

TYPE_ORDER = R["multiclass"]["labels"]
if "scored" not in st.session_state:
    st.session_state.scored = None

# ----------------------------------------------------------------------------- sidebar
st.sidebar.title("🛡️ IoT Intrusion Detection")
st.sidebar.caption("AIE323 Data Mining · Project 4 · TON_IoT network data")
page = st.sidebar.radio("Navigate", ["📊 Attack analytics", "🔎 Score traffic", "📈 Model performance",
                                     "🧪 What-If simulator", "🤖 AI assistant", "ℹ️ About & limitations"])
threshold = st.sidebar.slider("Decision threshold P(attack)", 0.05, 0.95, 0.50, 0.05,
                              help="A flow is flagged as an attack when the model's probability ≥ this value.")
st.sidebar.markdown("---")
st.sidebar.caption("Predictions are statistical estimates from models trained on a lab test-bed; "
                   "they support — not replace — an analyst's judgement.")


# ============================================================================= 1. analytics
if page == "📊 Attack analytics":
    st.title("📊 Network attack analytics")
    d = R["dataset"]
    bm = R["binary"]["deployed_test_metrics"]
    c = st.columns(5)
    c[0].metric("Connections (clean)", f"{d['rows_clean']:,}", f"-{d['duplicates_removed']:,} duplicates", delta_color="off")
    c[1].metric("Attack share", f"{d['attack_share_pct']:.1f}%")
    c[2].metric("Attack types", len(TYPE_ORDER) - 1)
    c[3].metric("Detector recall (test)", f"{bm['recall']:.2%}")
    c[4].metric("False-alarm rate (test)", f"{bm['false_alarm_rate']:.2%}")

    f1c, f2c = st.columns([1.3, 1])
    with f1c:
        vc = DATA["type"].value_counts().reindex(TYPE_ORDER)
        fig = px.bar(x=vc.index, y=vc.values, color=vc.index, color_discrete_map={t: type_color(t) for t in vc.index},
                     labels={"x": "", "y": "connections"}, title="Connections per type (blue = normal)", text=vc.values)
        fig.update_traces(texttemplate="%{text:,}", textposition="outside", marker_line_width=0,
                          hovertemplate="%{x}: %{y:,} flows<extra></extra>")
        st.plotly_chart(style(fig).update_layout(showlegend=False), width="stretch")
    with f2c:
        sel = st.multiselect("Types to compare", TYPE_ORDER, default=["normal", "ddos", "scanning", "xss", "mitm"])
        sub = DATA[DATA["type"].isin(sel or TYPE_ORDER)]
        ct = pd.crosstab(sub["type"], sub["proto"], normalize="index").mul(100).round(1).reset_index().melt(
            id_vars="type", var_name="proto", value_name="pct")
        fig = px.bar(ct, y="type", x="pct", color="proto", orientation="h", title="Protocol mix (% of type)",
                     color_discrete_sequence=[BLUE, ORANGE, AQUA], labels={"pct": "% of connections", "type": ""})
        fig.update_traces(marker_line_color="white", marker_line_width=1.5,
                          hovertemplate="%{y} · %{fullData.name}: %{x:.1f}%<extra></extra>")
        st.plotly_chart(style(fig), width="stretch")

    g1, g2 = st.columns(2)
    with g1:
        cs = pd.crosstab(DATA["type"], DATA["conn_state"], normalize="index").mul(100).loc[TYPE_ORDER]
        cs = cs[cs.max().sort_values(ascending=False).index[:8]]
        fig = px.imshow(cs.round(1), text_auto=".0f", color_continuous_scale="Blues", aspect="auto",
                        title="Connection state by type (% of type)", labels=dict(color="%"))
        st.plotly_chart(style(fig, 400), width="stretch")
    with g2:
        feat = st.selectbox("Numeric feature", ["duration", "src_bytes", "dst_bytes", "src_pkts", "dst_pkts",
                                                 "src_ip_bytes", "dst_ip_bytes"], index=5)
        smp = DATA.sample(min(30000, len(DATA)), random_state=1)
        smp = smp.assign(log_value=np.log10(smp[feat].clip(lower=0) + (1e-6 if feat == "duration" else 1)))
        fig = px.box(smp, x="log_value", y="type", category_orders={"type": TYPE_ORDER}, points=False,
                     color="type", color_discrete_map={t: type_color(t) for t in TYPE_ORDER},
                     title=f"log10({feat}) by type (30k sample)", labels={"log_value": f"log10({feat})", "type": ""})
        st.plotly_chart(style(fig, 400).update_layout(showlegend=False), width="stretch")

    top_ports = DATA["dst_port"].value_counts().index[:10]
    pt = pd.crosstab(DATA.loc[DATA["dst_port"].isin(top_ports), "type"],
                     DATA.loc[DATA["dst_port"].isin(top_ports), "dst_port"]).reindex(TYPE_ORDER).fillna(0)
    fig = px.imshow(np.log10(pt + 1), color_continuous_scale="Blues", aspect="auto",
                    title="Top-10 destination ports × type (colour = log10 count; hover for count)",
                    labels=dict(x="dst_port", y="", color="log10"))
    fig.update_traces(customdata=pt.values, hovertemplate="%{y} → port %{x}: %{customdata:,} flows<extra></extra>")
    fig.update_xaxes(type="category")
    st.plotly_chart(style(fig, 380), width="stretch")
    with st.expander("Attack profiles table (medians and dominant values per type)"):
        st.dataframe(pd.DataFrame(R["type_profile"]).set_index("type"), width="stretch")


# ============================================================================= 2. scoring
elif page == "🔎 Score traffic":
    st.title("🔎 Score network traffic")
    st.write("Upload Zeek/TON_IoT connection records (CSV). The app runs the **real trained pipelines**: "
             "binary detector → P(attack), multiclass model → attack type, Isolation Forest → anomaly score.")
    tab_up, tab_manual = st.tabs(["📁 Batch CSV upload", "✍️ Manual single flow"])
    with tab_up:
        cA, cB = st.columns([2, 1])
        up = cA.file_uploader("CSV file", type=["csv"])
        use_sample = cB.button("Use demo flows (600 labelled test flows)")
        cB.download_button("Download sample CSV", (ROOT / "artifacts/sample_upload.csv").read_bytes(),
                           "sample_upload.csv", "text/csv")
        with st.expander("Required columns"):
            st.code(", ".join(F.REQUIRED_INPUT_COLS))
            st.caption("Extra columns (IPs, labels, …) are ignored by the models. '-' means 'not applicable'.")
        raw = None
        if use_sample:
            raw = DEMO.copy()
            st.session_state.src_name = "sample (demo_flows.csv, with true labels)"
        elif up is not None:
            try:
                raw = pd.read_csv(up, low_memory=False)
                st.session_state.src_name = up.name
            except Exception as e:  # noqa: BLE001
                st.error(f"Could not read the CSV: {e}")
        if raw is not None:
            clean, errors, warns = F.validate_input(raw)
            for w in warns:
                st.warning(w)
            if errors:
                for e in errors:
                    st.error(e)
            else:
                with st.spinner(f"Scoring {len(clean):,} flows…"):
                    st.session_state.scored = score_flows(clean, bin_model, mul_model, iso, threshold)
        S = st.session_state.scored
        if S is not None:
            S = S.assign(pred_label=(S["p_attack"] >= threshold).astype(int))
            st.session_state.scored = S
            st.subheader(f"Results — {st.session_state.get('src_name', 'upload')}")
            k = st.columns(4)
            k[0].metric("Flows scored", f"{len(S):,}")
            k[1].metric("Flagged as attack", f"{S['pred_label'].sum():,}", f"{S['pred_label'].mean():.1%}", delta_color="off")
            k[2].metric("Anomalous (Isolation Forest)", f"{S['anomaly_flag'].sum():,}")
            if "type" in S.columns:
                k[3].metric("Type accuracy vs true labels", f"{(S['type'] == S['pred_type']).mean():.2%}")
            c1, c2 = st.columns(2)
            vc = S["pred_type"].value_counts()
            fig = px.bar(x=vc.index, y=vc.values, color=vc.index, color_discrete_map={t: type_color(t) for t in vc.index},
                         title="Predicted attack type", labels={"x": "", "y": "flows"})
            c1.plotly_chart(style(fig).update_layout(showlegend=False), width="stretch")
            fig = px.histogram(S, x="p_attack", nbins=40, title="Distribution of P(attack)", color_discrete_sequence=[BLUE])
            fig.add_vline(x=threshold, line_dash="dash", line_color=ORANGE, annotation_text=f"threshold {threshold}")
            c2.plotly_chart(style(fig), width="stretch")
            show_cols = ["pred_label", "p_attack", "pred_type", "type_confidence", "anomaly_flag", "anomaly_score",
                         "proto", "service", "conn_state", "dst_port", "duration", "src_bytes", "dst_bytes"]
            if "type" in S.columns:
                show_cols.insert(3, "type")
            only = st.checkbox("Show only flagged flows")
            view = S[S["pred_label"] == 1] if only else S
            st.dataframe(view[[c for c in show_cols if c in view.columns]].round(4), width="stretch", height=320)
            st.download_button("⬇️ Download scored CSV", S.to_csv(index=False).encode(), "scored_flows.csv", "text/csv")
            st.caption("Model outputs are probabilities learned from a lab dataset — investigate flagged flows before acting.")

    with tab_manual:
        st.write("Start from a real test flow of a chosen type, edit any field, and score it.")
        base_type = st.selectbox("Start from a flow of type", TYPE_ORDER, key="man_t")
        cand = DEMO[DEMO["type"] == base_type].reset_index(drop=True)
        i = st.number_input("Example #", 0, len(cand) - 1, 0, key="man_i")
        row = cand.iloc[int(i)]
        with st.form("manual"):
            m1, m2, m3 = st.columns(3)
            vals = {}
            vals["proto"] = m1.selectbox("proto", ["tcp", "udp", "icmp"], index=["tcp", "udp", "icmp"].index(row["proto"]))
            services = ["-", "dns", "http", "ssl", "dce_rpc", "smb", "ftp", "smb;gssapi", "gssapi"]
            vals["service"] = m2.selectbox("service", services, index=services.index(row["service"]) if row["service"] in services else 0)
            states = sorted(DATA["conn_state"].unique())
            vals["conn_state"] = m3.selectbox("conn_state", states, index=states.index(row["conn_state"]))
            for j, col in enumerate(["dst_port", "duration", "src_bytes", "dst_bytes", "src_pkts", "dst_pkts",
                                     "src_ip_bytes", "dst_ip_bytes", "missed_bytes"]):
                target = [m1, m2, m3][j % 3]
                if col == "duration":
                    vals[col] = target.number_input(col, 0.0, 1e6, float(row[col]), format="%.6f")
                else:
                    vals[col] = target.number_input(col, 0, 10**9, int(row[col]))
            go_btn = st.form_submit_button("Score this flow")
        if go_btn:
            one = row.to_frame().T.copy()
            for k2, v in vals.items():
                one[k2] = v
            clean, errors, warns = F.validate_input(one)
            if errors:
                st.error("; ".join(errors))
            else:
                s = score_flows(clean, bin_model, mul_model, iso, threshold).iloc[0]
                r1, r2, r3 = st.columns(3)
                r1.metric("P(attack)", f"{s['p_attack']:.3f}", "ATTACK" if s["pred_label"] else "normal", delta_color="off")
                r2.metric("Predicted type", s["pred_type"], f"confidence {s['type_confidence']:.2f}", delta_color="off")
                r3.metric("Anomaly score", f"{s['anomaly_score']:.3f}",
                          "anomalous" if s["anomaly_flag"] else "within normal range", delta_color="off")
                st.caption(f"The flow you started from was truly **{row['type']}**.")


# ============================================================================= 3. performance
elif page == "📈 Model performance":
    st.title("📈 Model performance (held-out test set)")
    t1, t2, t3, t4 = st.tabs(["Binary detection", "Attack-type classification", "PCA · anomaly · features", "Leakage check"])
    with t1:
        b = pd.DataFrame(R["binary"]["test"]).set_index("model")
        st.dataframe(b[["accuracy", "precision", "recall", "f1", "roc_auc", "pr_auc", "false_alarm_rate", "FP", "FN"]]
                     .sort_values("f1", ascending=False).style.format(precision=4)
                     .highlight_max(subset=["f1", "pr_auc"], color="#cce3fd"), width="stretch")
        long = b[["precision", "recall", "f1", "pr_auc"]].drop(index="Dummy (baseline)").reset_index().melt(
            id_vars="model", var_name="metric")
        fig = px.bar(long, x="value", y="model", color="metric", barmode="group", orientation="h",
                     color_discrete_sequence=[BLUE, ORANGE, AQUA, VIOLET], title="Test metrics (baseline omitted)",
                     range_x=[max(0, long["value"].min() - 0.05), 1.0])
        st.plotly_chart(style(fig, 420), width="stretch")
        st.caption(f"Deployed model: **{R['binary']['best_model']}** (tuned params: {R['binary']['tuned_params']}). "
                   "The dashboard uses a 100-tree copy for speed; its own test metrics are shown on the Attack-analytics page.")
    with t2:
        mres = pd.DataFrame(R["multiclass"]["test"]).set_index("model")
        st.dataframe(mres.sort_values("macro_f1", ascending=False).style.format(precision=4), width="stretch")
        pc = pd.DataFrame(R["multiclass"]["deployed_per_class"]).T.loc[TYPE_ORDER]
        c1, c2 = st.columns([1, 1.2])
        fig = px.bar(pc.reset_index(), x="recall", y="index", orientation="h", title="Per-class recall (deployed model)",
                     color_discrete_sequence=[BLUE], range_x=[min(0.5, pc["recall"].min() - .05), 1],
                     labels={"index": ""}, text="recall")
        fig.update_traces(texttemplate="%{text:.3f}", textposition="outside")
        c1.plotly_chart(style(fig, 420), width="stretch")
        cm = np.array(R["multiclass"]["confusion_matrix"])
        cmn = cm / cm.sum(axis=1, keepdims=True) * 100
        fig = px.imshow(cmn.round(1), x=TYPE_ORDER, y=TYPE_ORDER, color_continuous_scale="Blues", text_auto=".0f",
                        labels=dict(x="Predicted", y="Actual", color="% of row"), title="Confusion matrix (% of actual class)")
        fig.update_traces(customdata=cm, hovertemplate="actual %{y} → predicted %{x}: %{customdata:,} flows<extra></extra>")
        c2.plotly_chart(style(fig, 420), width="stretch")
        st.dataframe(pd.DataFrame(R["multiclass"]["top_confusions"]), width="stretch")
    with t3:
        c1, c2 = st.columns(2)
        imp = pd.Series(R["feature_importance"]["multiclass"]).sort_values().tail(15)
        fig = px.bar(x=imp.values, y=imp.index, orientation="h", title="Top-15 feature importance (multiclass RF)",
                     color_discrete_sequence=[BLUE], labels={"x": "importance", "y": ""})
        c1.plotly_chart(style(fig, 450), width="stretch")
        pca = pd.DataFrame(R["pca"]["comparison"])
        fig = px.bar(pca, x="representation", y="test macro-F1", color="model", barmode="group",
                     color_discrete_sequence=[BLUE, ORANGE], title="PCA vs original features (test macro-F1)")
        lo = pca["test macro-F1"].min()
        fig.update_yaxes(range=[max(0, lo - 0.05), 1])
        c2.plotly_chart(style(fig, 450), width="stretch")
        det = pd.Series(R["isolation_forest"]["detection_rate_by_type_pct"]).reindex(TYPE_ORDER)
        fig = px.bar(x=det.index, y=det.values, color=det.index, color_discrete_map={t: type_color(t) for t in det.index},
                     title="Isolation Forest (trained on normal only): % flagged per type", labels={"x": "", "y": "% flagged"})
        st.plotly_chart(style(fig).update_layout(showlegend=False), width="stretch")
        st.json({"isolation_forest": R["isolation_forest"]["metrics"], "dbscan": R["dbscan"]}, expanded=False)
        st.dataframe(pd.DataFrame(R["feature_selection"]), width="stretch")
    with t4:
        st.write("Cross-validated macro-F1 when identifier columns are kept vs dropped (training split only):")
        st.dataframe(pd.DataFrame(R["ablation"]), width="stretch")
        st.info("IP addresses / source ports identify lab machines, not behaviour. Keeping them inflates the score "
                "but would not generalise to a different network, so they are excluded from all deployed models.")


# ============================================================================= 4. What-If
elif page == "🧪 What-If simulator":
    st.title("🧪 What-If analysis")
    st.caption("Change inputs or settings → the real models are re-run → original vs modified results. "
               "Model outputs show association learned from data, **not causation**.")
    w1, w2, w3 = st.tabs(["① Modify a single flow", "② Change the decision threshold", "③ Transform a whole batch"])

    with w1:
        c0, c1 = st.columns([1, 2])
        t = c0.selectbox("Start from a real test flow of type", TYPE_ORDER, index=TYPE_ORDER.index("scanning"))
        pool = DEMO[DEMO["type"] == t].reset_index(drop=True)
        k = c0.slider("Example #", 0, len(pool) - 1, 0)
        base = pool.iloc[[k]].drop(columns=["label", "type"])
        b = base.iloc[0]
        c0.dataframe(b[["proto", "service", "conn_state", "dst_port", "duration", "src_bytes", "dst_bytes",
                        "src_pkts", "dst_pkts"]].astype(str).rename("original value"), width="stretch")
        with c1:
            st.markdown("**Modify the flow**")
            s1, s2 = st.columns(2)
            dur_f = s1.select_slider("duration × factor", [0, 0.01, 0.1, 0.5, 1, 2, 10, 100, 1000], value=1)
            sb_f = s1.select_slider("src_bytes × factor", [0, 0.1, 0.5, 1, 2, 10, 100, 1000], value=1)
            db_f = s2.select_slider("dst_bytes × factor", [0, 0.1, 0.5, 1, 2, 10, 100, 1000], value=1)
            sp_add = s1.slider("extra src packets", -int(b["src_pkts"]), 200, 0)
            dp_add = s2.slider("extra dst packets", -int(b["dst_pkts"]), 200, 0)
            states = sorted(DATA["conn_state"].unique())
            cs_new = s2.selectbox("conn_state", states, index=states.index(b["conn_state"]))
            services = ["-", "dns", "http", "ssl", "dce_rpc", "smb", "ftp"]
            sv_new = s1.selectbox("service", services, index=services.index(b["service"]) if b["service"] in services else 0)
            port_new = s2.number_input("dst_port", 0, 65535, int(b["dst_port"]))
        mod = base.copy()
        r = mod.iloc[0].copy()
        r["duration"] = b["duration"] * dur_f
        r["src_bytes"] = round(b["src_bytes"] * sb_f)
        r["dst_bytes"] = round(b["dst_bytes"] * db_f)
        r["src_pkts"] = max(0, b["src_pkts"] + sp_add)
        r["dst_pkts"] = max(0, b["dst_pkts"] + dp_add)
        r["conn_state"], r["service"], r["dst_port"] = cs_new, sv_new, port_new
        r = keep_consistent(r)
        mod.iloc[0] = r
        res = compare_record(base, mod, bin_model, mul_model, iso)
        m1, m2, m3 = st.columns(3)
        m1.metric("P(attack)", f"{res['p_attack'][1]:.3f}", f"{res['p_attack'][1] - res['p_attack'][0]:+.3f} vs original")
        m2.metric("Predicted type", res["pred_type"][1], f"original: {res['pred_type'][0]}", delta_color="off")
        m3.metric("Anomaly score", f"{res['anomaly_score'][1]:.3f}",
                  f"{res['anomaly_score'][1] - res['anomaly_score'][0]:+.3f} (threshold {res['anomaly_threshold']:.3f})",
                  delta_color="inverse")
        cp = res["class_probs"].reindex(TYPE_ORDER).reset_index().rename(columns={"index": "type"}).melt(
            id_vars="type", var_name="version", value_name="probability")
        fig = px.bar(cp, x="type", y="probability", color="version", barmode="group",
                     color_discrete_map={"original": GREY, "modified": BLUE}, title="Class probabilities: original vs modified")
        st.plotly_chart(style(fig, 380), width="stretch")
        changed = {c: (b[c], r[c]) for c in ["duration", "src_bytes", "dst_bytes", "src_pkts", "dst_pkts", "src_ip_bytes",
                                            "dst_ip_bytes", "conn_state", "service", "dst_port"] if str(b[c]) != str(r[c])}
        if changed:
            st.caption("Changed fields: " + "; ".join(f"`{c}` {o} → {n}" for c, (o, n) in changed.items()) +
                       " (IP-level byte counters are auto-adjusted to stay ≥ payload + headers).")

    with w2:
        t_new = st.slider("New threshold", 0.05, 0.95, float(threshold), 0.05, key="thr_w")
        a, bq = threshold_effect(TP, 0.5), threshold_effect(TP, t_new)
        k = st.columns(5)
        for col, (name, key, fmt, inv) in zip(k, [("Recall", "recall", "{:.4f}", False), ("Precision", "precision", "{:.4f}", False),
                                               ("F1", "f1", "{:.4f}", False), ("False alarms (FP)", "FP", "{:,}", True),
                                               ("Missed attacks (FN)", "FN", "{:,}", True)]):
            diff = bq[key] - a[key]
            col.metric(name, fmt.format(bq[key]), (f"{diff:+.4f}" if isinstance(diff, float) else f"{diff:+,}") + " vs 0.5",
                       delta_color="inverse" if inv else "normal")
        fr = pd.DataFrame({"threshold 0.5": a["flag_rate_by_type"], f"threshold {t_new}": bq["flag_rate_by_type"]}).reindex(TYPE_ORDER).rename_axis("type")
        fig = px.bar(fr.reset_index().melt(id_vars="type", var_name="setting", value_name="% flagged"), x="type",
                     y="% flagged", color="setting", barmode="group", color_discrete_sequence=[GREY, BLUE],
                     title="% of test flows flagged as attack, per true type (normal = false alarms)")
        st.plotly_chart(style(fig, 380), width="stretch")
        curve = pd.DataFrame([threshold_effect(TP, x) for x in np.round(np.arange(0.05, 0.96, 0.05), 2)])
        fig = go.Figure()
        fig.add_scatter(x=curve["threshold"], y=curve["FP"], name="false alarms", line=dict(color=BLUE, width=2))
        fig.add_scatter(x=curve["threshold"], y=curve["FN"], name="missed attacks", line=dict(color=ORANGE, width=2))
        fig.add_vline(x=t_new, line_dash="dash", line_color=GREY)
        fig.update_layout(title="Errors on the test set vs threshold", xaxis_title="threshold", yaxis_title="flows")
        st.plotly_chart(style(fig, 330), width="stretch")

    with w3:
        st.write("Apply a transformation to every flow of a batch and re-score it (e.g. *what if attackers padded their "
                 "packets?*, *what if all traffic went over UDP?*).")
        src = st.radio("Batch", ["Demo test flows (600, labelled)", "My scored upload"], horizontal=True)
        batch = DEMO.copy() if src.startswith("Demo") or st.session_state.scored is None else st.session_state.scored
        if src == "My scored upload" and st.session_state.scored is None:
            st.info("No upload scored yet — using the demo batch.")
        only_t = st.multiselect("Only modify flows of true type (demo batch)", TYPE_ORDER, default=[]) if "type" in batch.columns else []
        q1, q2, q3 = st.columns(3)
        fb = q1.select_slider("bytes (src & dst) × factor", [0.1, 0.5, 1, 2, 5, 10, 100], value=1)
        fp_ = q2.select_slider("packets (src & dst) × factor", [0.5, 1, 2, 5, 10], value=1)
        fd = q3.select_slider("duration × factor", [0.01, 0.1, 1, 10, 100], value=1)
        proto_o = q1.selectbox("force protocol", [None, "tcp", "udp", "icmp"])
        state_o = q2.selectbox("force conn_state", [None] + sorted(DATA["conn_state"].unique()))
        base_cols = [c for c in batch.columns if c not in ("p_attack", "pred_label", "pred_type", "type_confidence",
                                                           "anomaly_score", "anomaly_flag")]
        orig = batch[base_cols].copy()
        mask = orig["type"].isin(only_t) if only_t else pd.Series(True, index=orig.index)
        modified = orig.copy()
        factors = {"src_bytes": fb, "dst_bytes": fb, "src_ip_bytes": fb, "dst_ip_bytes": fb, "src_pkts": fp_,
                   "dst_pkts": fp_, "duration": fd}
        modified.loc[mask] = scale_batch(orig.loc[mask], factors, {"proto": proto_o, "conn_state": state_o})
        s0 = score_flows(orig, bin_model, mul_model, iso, threshold)
        s1 = score_flows(modified, bin_model, mul_model, iso, threshold)
        k = st.columns(3)
        k[0].metric("Flagged as attack", f"{s1['pred_label'].sum():,}", f"{s1['pred_label'].sum() - s0['pred_label'].sum():+,}")
        k[1].metric("Anomalous", f"{s1['anomaly_flag'].sum():,}", f"{s1['anomaly_flag'].sum() - s0['anomaly_flag'].sum():+,}")
        k[2].metric("Flows whose predicted type changed", f"{(s0['pred_type'] != s1['pred_type']).sum():,}")
        vc = (pd.DataFrame({"original": s0["pred_type"].value_counts(), "modified": s1["pred_type"].value_counts()})
              .reindex(TYPE_ORDER).fillna(0).rename_axis("type"))
        fig = px.bar(vc.reset_index().melt(id_vars="type", var_name="version", value_name="flows"), x="type", y="flows",
                     color="version", barmode="group", color_discrete_map={"original": GREY, "modified": BLUE},
                     title="Predicted type distribution: original vs modified batch", labels={"type": ""})
        st.plotly_chart(style(fig, 380), width="stretch")
        if "type" in batch.columns:
            tr = pd.DataFrame({"type": orig["type"], "orig": s0["pred_label"], "mod": s1["pred_label"]})
            det = tr.groupby("type")[["orig", "mod"]].mean().mul(100).round(1).rename(
                columns={"orig": "% flagged (original)", "mod": "% flagged (modified)"}).reindex(TYPE_ORDER)
            st.dataframe(det, width="stretch")


# ============================================================================= 5. Assistant
elif page == "🤖 AI assistant":
    st.title("🤖 Smart data-mining assistant")
    st.caption("Answers come only from this project's data, saved model results and your scored upload. "
               "Every answer shows the evidence it is based on.")
    assistant = ProjectAssistant(R, DATA, TP)
    try:
        key = st.secrets.get("LLM_API_KEY", "") or os.getenv("LLM_API_KEY", "")
        base_url = st.secrets.get("LLM_BASE_URL", "") or os.getenv("LLM_BASE_URL", "https://api.groq.com/openai/v1")
        model_name = st.secrets.get("LLM_MODEL", "") or os.getenv("LLM_MODEL", "llama-3.1-8b-instant")
    except Exception:  # no secrets file
        key, base_url, model_name = os.getenv("LLM_API_KEY", ""), os.getenv("LLM_BASE_URL", "https://api.groq.com/openai/v1"), os.getenv("LLM_MODEL", "llama-3.1-8b-instant")
    use_llm = st.toggle("Natural-language phrasing with an LLM", value=bool(key), disabled=not key,
                        help="Optional. Set LLM_API_KEY (OpenAI-compatible, e.g. Groq) in Streamlit secrets. "
                             "The LLM only rephrases the grounded evidence.")
    if "chat" not in st.session_state:
        st.session_state.chat = []
    cols = st.columns(3)
    clicked = None
    for j, qq in enumerate(SUGGESTED_QUESTIONS[:9]):
        if cols[j % 3].button(qq, key=f"sq{j}", width="stretch"):
            clicked = qq
    if st.button("🗑️ Clear chat"):
        st.session_state.chat = []
    for msg in st.session_state.chat:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])
            if msg.get("evidence") is not None:
                with st.expander("Evidence used"):
                    st.dataframe(msg["evidence"], width="stretch")
    q = st.chat_input("Ask about the data, models, attacks or your uploaded file…") or clicked
    if q:
        st.session_state.chat.append({"role": "user", "content": q})
        ans = assistant.answer(q, st.session_state.scored)
        text = ans.text
        if use_llm and key and ans.intent != "unknown":
            try:
                text = llm_rephrase(q, ans, key, base_url, model_name) + f"\n\n> Grounded answer: {ans.text}"
            except Exception as e:  # noqa: BLE001
                text = ans.text + f"\n\n_(LLM unavailable: {type(e).__name__}; showing grounded answer.)_"
        st.session_state.chat.append({"role": "assistant", "content": text + f"\n\n_intent: `{ans.intent}`_",
                                      "evidence": ans.evidence})
        st.rerun()


# ============================================================================= 6. About
else:
    st.title("ℹ️ About this application")
    d = R["dataset"]
    st.markdown(f"""
**Data.** TON_IoT network dataset (UNSW Canberra) — {d['rows_raw']:,} Zeek connection records, {d['duplicates_removed']:,}
exact duplicates removed → {d['rows_clean']:,} flows; normal + 9 attack types.

**Pipeline (identical in training and here).** `src/features.py`: clean `'-'` placeholders → engineered flow features
(byte/packet ratios, rates, zero-payload flags, port class …) → `log1p` + standardisation for numerics, one-hot for
categoricals → model. IP addresses and source ports are **excluded** to avoid test-bed leakage.

**Models.** Binary: {R['binary']['best_model']}. Multiclass: {R['multiclass']['best_model']}. Unsupervised:
Isolation Forest trained on normal traffic only (threshold = 95th percentile of normal scores).

**Limitations.**
- Trained on one lab test-bed (TON_IoT); real enterprise traffic will differ → expect lower accuracy (concept/domain shift).
- *mitm* has only ~1,000 examples → its recall is the least reliable.
- Flow-level features only: no payload inspection, no time-window aggregation across flows.
- Probabilities are not calibrated against real-world attack base rates; a 0.9 score is not a 90% certainty in production.
- Predictions show statistical association, not causation; they are decision support for an analyst.
""")
    st.caption(f"Library versions used for training: {R.get('versions', {})}")
