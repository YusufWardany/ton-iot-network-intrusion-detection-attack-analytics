"""What-If simulator: modify a flow (from a real test flow or a typical-flow preset), sensitivity sweep,
saved scenario comparison, threshold change, batch transformation. Every result is a real model call."""
from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go_
import streamlit as st

from src import ui
from src.ctx import load_presets
from src.whatif import (compare_record, comparison_table, consistency_report, scale_batch, score_flows, sensitivity,
                        threshold_effect)
from views.common import top_bar

SHOW = ["proto", "service", "conn_state", "dst_port", "duration", "src_bytes", "dst_bytes", "src_pkts", "dst_pkts", "src_ip_bytes",
        "dst_ip_bytes"]


def _base_picker(c, key: str, col):
    """Returns (label, base_row_df) from either a real labelled test flow or a typical-flow preset."""
    presets = load_presets()
    kind = col.radio("Start from", ["Typical flow of a type (preset)", "Real test flow"], key=f"{key}_kind")
    if kind.startswith("Typical"):
        name = col.selectbox("Preset", list(presets), index=list(presets).index("Typical scanning") if "Typical scanning" in presets else 0,
                             key=f"{key}_preset")
        p = presets[name]
        col.caption(f"Built from real data: most common (proto, service, conn_state) of that type and its most frequent port; "
                    f"{p['support']:,} of {p['of']:,} flows share this pattern; volumes = medians.")
        return name, p["row"].copy()
    t = col.selectbox("Type", c.type_order, index=c.type_order.index("scanning"), key=f"{key}_t")
    pool = c.demo[c.demo["type"] == t].reset_index(drop=True)
    k = col.slider("Example #", 0, len(pool) - 1, 0, key=f"{key}_k")
    return f"{t} test flow #{k}", pool.iloc[[k]].drop(columns=["label", "type"]).reset_index(drop=True)


def _tab_single(c):
    c0, c1 = st.columns([1, 2])
    label, base = _base_picker(c, "wi", c0)
    b = base.iloc[0]
    c0.dataframe(b[SHOW].astype(str).rename("original value"), width="stretch")
    with c1.form("wi_form"):
        st.markdown("**Modify the flow** (nothing is computed until you press Run)")
        s1, s2 = st.columns(2)
        dur_f = s1.select_slider("duration × factor", [0, 0.01, 0.1, 0.5, 1, 2, 10, 100, 1000], value=1)
        sb_f = s1.select_slider("src_bytes × factor", [0, 0.1, 0.5, 1, 2, 10, 100, 1000], value=1)
        db_f = s2.select_slider("dst_bytes × factor", [0, 0.1, 0.5, 1, 2, 10, 100, 1000], value=1)
        sb_add = s1.number_input("+ src_bytes (absolute)", 0, 10**7, 0)
        db_add = s2.number_input("+ dst_bytes (absolute)", 0, 10**7, 0)
        sp_add = s1.slider("extra src packets", -int(b["src_pkts"]), 200, 0)
        dp_add = s2.slider("extra dst packets", -int(b["dst_pkts"]), 200, 0)
        states = sorted(c.data["conn_state"].unique())
        cs_new = s2.selectbox("conn_state", states, index=states.index(b["conn_state"]) if b["conn_state"] in states else 0)
        services = ["-", "dns", "http", "ssl", "dce_rpc", "smb", "ftp"]
        sv_new = s1.selectbox("service", services, index=services.index(b["service"]) if b["service"] in services else 0)
        pr_new = s1.selectbox("proto", ["tcp", "udp", "icmp"], index=["tcp", "udp", "icmp"].index(b["proto"]))
        port_new = s2.number_input("dst_port", 0, 65535, int(b["dst_port"]))
        run1 = st.form_submit_button("Run simulation", icon=":material/play_arrow:", type="primary")
    if run1:
        mod = base.copy()
        r = mod.iloc[0].copy()
        r["duration"] = b["duration"] * dur_f
        r["src_bytes"] = round(b["src_bytes"] * sb_f) + sb_add
        r["dst_bytes"] = round(b["dst_bytes"] * db_f) + db_add
        r["src_pkts"] = max(0, b["src_pkts"] + sp_add)
        r["dst_pkts"] = max(0, b["dst_pkts"] + dp_add)
        r["conn_state"], r["service"], r["dst_port"], r["proto"] = cs_new, sv_new, port_new, pr_new
        r, notes = consistency_report(b, r)
        mod.iloc[0] = r
        st.session_state.wi1 = {"key": label, "base": b, "mod": r, "notes": notes,
                                "res": compare_record(base, mod, c.bin_model, c.mul_model, c.iso)}
    w = st.session_state.get("wi1")
    if w is None or w["key"] != label:
        st.info("Set the modifications and press **Run simulation**.")
        return
    res, r = w["res"], w["mod"]
    m1, m2, m3 = st.columns(3)
    m1.metric("P(attack)", f"{res['p_attack'][1]:.3f}", f"{res['p_attack'][1] - res['p_attack'][0]:+.3f} vs original")
    m2.metric("Predicted type", res["pred_type"][1], f"original: {res['pred_type'][0]}", delta_color="off")
    m3.metric("Anomaly score", f"{res['anomaly_score'][1]:.3f}",
              f"{res['anomaly_score'][1] - res['anomaly_score'][0]:+.3f} (threshold {res['anomaly_threshold']:.3f})", delta_color="inverse")
    for lvl, msg in w["notes"]:
        (st.info if lvl == "adjusted" else st.warning)(("Adjusted: " if lvl == "adjusted" else "Check: ") + msg)
    if not w["notes"]:
        st.success("Consistency checks passed: the modified flow is physically plausible.")
    cA, cB = st.columns([1, 1.3])
    cA.dataframe(comparison_table(w["base"], r, res, SHOW), width="stretch", hide_index=True, height=520)
    cp = res["class_probs"].reindex(c.type_order).reset_index().rename(columns={"index": "type"}).melt(
        id_vars="type", var_name="version", value_name="probability")
    fig = px.bar(cp, x="type", y="probability", color="version", barmode="group",
                 color_discrete_map={"original": ui.GREY, "modified": ui.BLUE}, title="Class probabilities: original vs modified")
    cB.plotly_chart(ui.style(fig, 500), width="stretch")
    sc = st.session_state.setdefault("wi_saved", [])
    name = st.text_input("Scenario name", value=f"{label} · modified", key="wi_sname")
    if st.button("Save this scenario for comparison", icon=":material/bookmark_add:"):
        sc.append({"scenario": name, "start": label, "proto": r["proto"], "service": r["service"], "conn_state": r["conn_state"],
                   "dst_port": int(r["dst_port"]), "src_bytes": int(r["src_bytes"]), "dst_bytes": int(r["dst_bytes"]),
                   "P(attack) orig": round(res["p_attack"][0], 4), "P(attack) mod": round(res["p_attack"][1], 4),
                   "type orig": res["pred_type"][0], "type mod": res["pred_type"][1],
                   "anomaly mod": round(res["anomaly_score"][1], 4)})
        st.toast(f"Scenario saved ({len(sc)} total) — see the Compare scenarios tab", icon=":material/bookmark:")


def _tab_sensitivity(c):
    st.write("Sweep **one** feature over a range while everything else stays fixed, and watch the real model outputs change.")
    a, b = st.columns([1, 2])
    label, base = _base_picker(c, "sv", a)
    feat = a.selectbox("Feature to sweep", ["src_bytes", "dst_bytes", "duration", "src_pkts", "dst_pkts", "dst_port"], key="sv_f")
    if feat == "dst_port":
        vals = [21, 22, 23, 53, 80, 135, 139, 443, 445, 1883, 3389, 4444, 8080]
    elif feat == "duration":
        vals = list(np.round(np.logspace(-4, 3, 15), 6))
    elif feat.endswith("pkts"):
        vals = [0, 1, 2, 3, 5, 8, 10, 20, 50, 100, 200, 500]
    else:
        vals = [0, 10, 50, 100, 300, 1_000, 3_000, 10_000, 30_000, 100_000, 1_000_000]
    if a.button("Run sweep", icon=":material/tune:", type="primary"):
        st.session_state.sv = {"key": (label, feat), "df": sensitivity(base, feat, vals, c.bin_model, c.mul_model, c.iso)}
    s = st.session_state.get("sv")
    if s is None or s["key"] != (label, feat):
        b.info("Pick a start flow and a feature, then press **Run sweep**.")
        return
    df = s["df"]
    fig = go_.Figure()
    fig.add_scatter(x=df[feat].astype(str) if feat == "dst_port" else df[feat], y=df["p_attack"], mode="lines+markers", name="P(attack)",
                    line=dict(color=ui.ORANGE, width=2), text=df["pred_type"], hovertemplate="%{x}: P=%{y:.3f} · %{text}<extra></extra>")
    fig.add_hline(y=c.threshold, line_dash="dash", line_color=ui.GREY, annotation_text=f"threshold {c.threshold:.2f}")
    if feat != "dst_port":
        fig.update_xaxes(type="log" if feat not in ("src_pkts", "dst_pkts") else "linear")
    fig.update_layout(title=f"P(attack) as {feat} changes ({label})")
    b.plotly_chart(ui.style(fig, 380, feat, "P(attack)").update_yaxes(range=[-0.02, 1.02]), width="stretch")
    b.dataframe(df.style.format({"p_attack": "{:.3f}", "type_confidence": "{:.3f}", "anomaly_score": "{:.3f}"}), width="stretch", hide_index=True)
    st.caption("Packet-dependent fields are kept consistent automatically. Association learned from data, not causation.")


def _tab_compare(c):
    sc = st.session_state.get("wi_saved", [])
    if not sc:
        st.info("Save scenarios from tab ① to compare them here.")
        return
    df = pd.DataFrame(sc)
    st.dataframe(df, width="stretch", hide_index=True)
    long = df.melt(id_vars="scenario", value_vars=["P(attack) orig", "P(attack) mod"], var_name="version", value_name="P(attack)")
    fig = px.bar(long, x="scenario", y="P(attack)", color="version", barmode="group",
                 color_discrete_map={"P(attack) orig": ui.GREY, "P(attack) mod": ui.BLUE}, title="Saved scenarios")
    fig.add_hline(y=c.threshold, line_dash="dash", line_color=ui.ORANGE)
    st.plotly_chart(ui.style(fig, 360), width="stretch")
    a, b = st.columns(2)
    a.download_button("Export scenarios CSV", df.to_csv(index=False).encode(), "whatif_scenarios.csv", "text/csv", icon=":material/download:")
    if b.button("Clear scenarios", icon=":material/delete:"):
        st.session_state.wi_saved = []
        st.rerun()


def _tab_threshold(c):
    t_new = st.slider("New threshold", 0.05, 0.95, float(c.threshold), 0.05, key="thr_w")
    a, bq = threshold_effect(c.tp, 0.5), threshold_effect(c.tp, t_new)
    k = st.columns(5)
    for col, (name, key, fmt, inv) in zip(k, [("Recall", "recall", "{:.4f}", False), ("Precision", "precision", "{:.4f}", False),
                                           ("F1", "f1", "{:.4f}", False), ("False alarms (FP)", "FP", "{:,}", True),
                                           ("Missed attacks (FN)", "FN", "{:,}", True)]):
        diff = bq[key] - a[key]
        col.metric(name, fmt.format(bq[key]), (f"{diff:+.4f}" if isinstance(diff, float) else f"{diff:+,}") + " vs 0.5",
                   delta_color="inverse" if inv else "normal")
    fr = pd.DataFrame({"threshold 0.5": a["flag_rate_by_type"], f"threshold {t_new}": bq["flag_rate_by_type"]}).reindex(c.type_order).rename_axis("type")
    fig = px.bar(fr.reset_index().melt(id_vars="type", var_name="setting", value_name="% flagged"), x="type", y="% flagged", color="setting",
                 barmode="group", color_discrete_sequence=[ui.GREY, ui.BLUE],
                 title="% of test flows flagged as attack, per true type (normal = false alarms)")
    st.plotly_chart(ui.style(fig, 380), width="stretch")
    def _apply():
        st.session_state.thr = st.session_state.thr_w
        st.toast(f"Decision threshold set to {st.session_state.thr_w:.2f}", icon=":material/check:")

    st.button(f"Apply {t_new:.2f} to the whole app", icon=":material/check:", on_click=_apply)


def _tab_batch(c):
    st.write("Apply a transformation to every flow of a batch and re-score it (e.g. *what if attackers padded their packets?*).")
    res_up = c.score_res
    opts = ["Demo test flows (600, labelled)"] + (["My scored upload (preview rows)"] if res_up is not None else [])
    with st.form("wi3_form"):
        src = st.radio("Batch", opts, horizontal=True)
        cap = st.select_slider("Max rows to simulate (resource limit)", [200, 500, 1000, 2000, 5000], value=1000)
        only_t = st.multiselect("Only modify flows whose TRUE type is (needs labels; empty = all)", c.type_order, default=[])
        q1, q2, q3 = st.columns(3)
        fb = q1.select_slider("bytes (src & dst) × factor", [0.1, 0.5, 1, 2, 5, 10, 100], value=1)
        fp_ = q2.select_slider("packets (src & dst) × factor", [0.5, 1, 2, 5, 10], value=1)
        fd = q3.select_slider("duration × factor", [0.01, 0.1, 1, 10, 100], value=1)
        proto_o = q1.selectbox("force protocol", [None, "tcp", "udp", "icmp"])
        state_o = q2.selectbox("force conn_state", [None] + sorted(c.data["conn_state"].unique()))
        run3 = st.form_submit_button("Run batch simulation", icon=":material/play_arrow:", type="primary")
    if run3:
        batch = (c.demo.copy() if src.startswith("Demo") else res_up.preview.copy()).head(cap)
        drop = [k for k in ("p_attack", "pred_label", "pred_type", "type_confidence", "anomaly_score", "anomaly_flag", "score_status",
                            "risk_level", "row_number") if k in batch.columns]
        orig = batch.drop(columns=drop)
        has_t = "type" in orig.columns
        mask = orig["type"].isin(only_t) if (only_t and has_t) else pd.Series(True, index=orig.index)
        modified = orig.copy()
        factors = {"src_bytes": fb, "dst_bytes": fb, "src_ip_bytes": fb, "dst_ip_bytes": fb, "src_pkts": fp_, "dst_pkts": fp_, "duration": fd}
        modified.loc[mask] = scale_batch(orig.loc[mask], factors, {"proto": proto_o, "conn_state": state_o})
        inputs = lambda d: d.drop(columns=[k for k in ("label", "type") if k in d.columns])  # noqa: E731
        st.session_state.wi3 = {"orig": orig, "mask": mask, "has_t": has_t, "src": src, "n_mod": int(mask.sum()),
                                "s0": score_flows(inputs(orig), c.bin_model, c.mul_model, c.iso, c.threshold),
                                "s1": score_flows(inputs(modified), c.bin_model, c.mul_model, c.iso, c.threshold),
                                "warn": bool(only_t and not has_t)}
    w = st.session_state.get("wi3")
    if w is None:
        st.info("Choose a transformation and press **Run batch simulation**.")
        return
    s0, s1 = w["s0"], w["s1"]
    if w["warn"]:
        st.warning("This batch has no true labels, so the type filter was ignored (all rows modified).")
    st.caption(f"{w['src']}: {len(w['orig']):,} rows simulated, {w['n_mod']:,} modified.")
    k = st.columns(3)
    k[0].metric("Flagged as attack", f"{s1['pred_label'].sum():,}", f"{s1['pred_label'].sum() - s0['pred_label'].sum():+,}")
    k[1].metric("Anomalous", f"{s1['anomaly_flag'].sum():,}", f"{s1['anomaly_flag'].sum() - s0['anomaly_flag'].sum():+,}")
    k[2].metric("Flows whose predicted type changed", f"{(s0['pred_type'] != s1['pred_type']).sum():,}")
    vc = (pd.DataFrame({"original": s0["pred_type"].value_counts(), "modified": s1["pred_type"].value_counts()})
          .reindex(c.type_order).fillna(0).rename_axis("type"))
    fig = px.bar(vc.reset_index().melt(id_vars="type", var_name="version", value_name="flows"), x="type", y="flows", color="version",
                 barmode="group", color_discrete_map={"original": ui.GREY, "modified": ui.BLUE},
                 title="Predicted type distribution: original vs modified batch", labels={"type": ""})
    st.plotly_chart(ui.style(fig, 380), width="stretch")
    if w["has_t"]:
        o = w["orig"]
        tr = pd.DataFrame({"type": o["type"].values, "det_o": s0["pred_label"].values, "det_m": s1["pred_label"].values,
                           "ok_o": (s0["pred_type"].values == o["type"].values), "ok_m": (s1["pred_type"].values == o["type"].values)})
        det = tr.groupby("type")[["det_o", "det_m", "ok_o", "ok_m"]].mean().mul(100).round(1).rename(columns={
            "det_o": "% flagged (orig)", "det_m": "% flagged (mod)", "ok_o": "% correct type (orig)", "ok_m": "% correct type (mod)"}
        ).reindex([t for t in c.type_order if t in set(tr["type"])])
        st.dataframe(det, width="stretch")


def render(c):
    top_bar(c, "What-If simulator", "Change inputs → re-run the real models → compare")
    st.caption("Every number here is a fresh call to the deployed models. Model outputs show association learned from data, **not causation**.")
    tabs = st.tabs(["① Modify a flow", "② Sensitivity sweep", "③ Compare scenarios", "④ Decision threshold", "⑤ Transform a batch"])
    with tabs[0]:
        _tab_single(c)
    with tabs[1]:
        _tab_sensitivity(c)
    with tabs[2]:
        _tab_compare(c)
    with tabs[3]:
        _tab_threshold(c)
    with tabs[4]:
        _tab_batch(c)
