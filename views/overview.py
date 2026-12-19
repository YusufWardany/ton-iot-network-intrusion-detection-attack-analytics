"""Overview dashboard — the command-centre page (layout of the approved mockup, every control live)."""
from __future__ import annotations

import pandas as pd
import plotly.graph_objects as go_
import streamlit as st

from src import ui
from src.ctx import go
from src.whatif import score_flows
from views.common import THREAT_RULE, current_summary, report_button, search_filter, threat_level, top_bar

ENGINEERED = {"src_bytes_per_pkt", "dst_bytes_per_pkt", "src_header_overhead", "pkts_ratio", "bytes_ratio", "total_bytes",
              "total_pkts", "bytes_per_sec", "pkts_per_sec", "is_zero_payload", "is_zero_duration", "has_dns", "has_http",
              "has_ssl", "dst_port_class"}


def _status_strip(c, s):
    share = s["counts"]["attack"] / max(1, s["scored"])
    lvl, st_ = threat_level(share)
    col = ui.STATUS[st_]
    items = [("SYSTEM STATUS", f'<span style="color:{ui.GOOD}">● Models online</span>'),
             ("DATA ON SCREEN", f'{s["short"]}'),
             ("REPLAY RATE", f'{st.session_state.get("replay_speed", 20)} flows/s <small>simulated</small>'),
             ("THREAT LEVEL", f'<span style="color:{col}">▲ {lvl} · {share:.1%} flagged</span>'),
             ("ACTIVE MODELS", "Binary RF · Type RF · Isolation Forest")]
    cells = "".join(f'<div class="nid-strip-i"><div class="l">{k}</div><div class="v">{v}</div></div>' for k, v in items)
    a, b, d = st.columns([7.4, 1.5, 1.6], vertical_alignment="center")
    a.markdown(f'<div class="nid-strip">{cells}</div>', unsafe_allow_html=True, help=THREAT_RULE)
    b.button("Run live replay", icon=":material/play_arrow:", type="primary", width="stretch", key="ov_replay",
             on_click=go, args=("Live traffic replay",), kwargs={"replay_autostart": True})
    with d:
        report_button(c, "ov_pdf")


def _kpis(c, s):
    n = max(1, s["scored"])
    cnt, risk = s["counts"], s["risk"]
    bm = c.R["binary"]["deployed_test_metrics"]
    top = sorted(((k, v) for k, v in s["pred_types"].items() if k != "normal"), key=lambda x: -x[1])
    mx = max([v for _, v in top] + [1])
    bars = "".join(f'<div class="nid-mini"><span>{k}</span><i><b style="width:{v / mx * 100:.0f}%"></b></i><em>{v:,}</em></div>'
                   for k, v in top[:4])
    rest = " · ".join(f"{k} {v:,}" for k, v in top[4:])
    types_card = (f'<div class="nid-kpi" style="--acc:{ui.ORANGE}"><div class="l">Predicted attack types</div>'
                  f'<div style="margin-top:6px">{bars}</div><div class="s" style="color:{ui.TEXT_3}">{rest}</div></div>')
    ui.kpi_row([
        ui.kpi("Flows scored", f"{s['scored']:,}", sub=f"{s['short']} · {s['chunks']} chunks · {s['seconds']} s", status="info"),
        ui.kpi("Attacks flagged", f"{cnt['attack']:,}", sub=f"{cnt['attack'] / n:.1%} · {risk.get('Critical', 0):,} critical risk",
               status="critical"),
        ui.kpi("Anomalies · Isolation Forest", f"{cnt['anomalies']:,}", sub=f"{cnt['anomalies'] / n:.1%} of scored flows",
               status="warning"),
        ui.kpi("Binary detector · test set", f"{bm['f1']:.4f}", unit="F1",
               sub=f"recall {bm['recall']:.2%} · false alarms {bm['false_alarm_rate']:.2%}", status="good"),
        types_card])


def _timeline(c, s):
    w = pd.DataFrame(s["windows"])
    if w.empty:
        ui.note("No windows to show yet.", "info")
        return
    x = list(range(len(w)))
    fig = go_.Figure()
    # phase bands by the true (or predicted) dominant type
    phases, start = [], 0
    for i in range(1, len(w) + 1):
        if i == len(w) or w["true_type"].iloc[i] != w["true_type"].iloc[start]:
            phases.append((w["true_type"].iloc[start], start, i - 1))
            start = i
    for k, (name, a, b) in enumerate(phases):
        fig.add_vrect(x0=a - .5, x1=b + .5, fillcolor="rgba(51,140,237,0.10)" if name == "normal" else
                      ("rgba(255,255,255,0.025)" if k % 2 else "rgba(0,0,0,0)"), line_width=0, layer="below")
        fig.add_annotation(x=(a + b) / 2, y=-0.13, yref="paper", text=name, showarrow=False,
                           font=dict(size=10.5, color="#7fb6f2" if name == "normal" else ui.TEXT_2))
    fig.add_scatter(x=x, y=w["attacks"], name="attacks flagged (RF)", mode="lines", line=dict(color=ui.ORANGE, width=2.2),
                    fill="tozeroy", fillcolor="rgba(231,102,36,0.12)",
                    customdata=w[["start", "end", "flows"]].values,
                    hovertemplate="rows %{customdata[0]:,}–%{customdata[1]:,}<br>%{y:,} of %{customdata[2]:,} flagged<extra></extra>")
    fig.add_scatter(x=x, y=w["anomalies"], name="anomalies (IsoForest)", mode="lines",
                    line=dict(color=ui.BLUE, width=2, dash="dash"), hovertemplate="%{y:,} anomalous<extra></extra>")
    # annotate the largest drop in attacks (e.g. start of the benign phase)
    d = w["attacks"].diff()
    if len(d.dropna()) and d.min() < -0.3 * w["attacks"].max():
        i = int(d.idxmin())
        fig.add_annotation(x=i, y=w["attacks"].iloc[i], text=f"flagged drops {int(w['attacks'].iloc[i - 1]):,} → {int(w['attacks'].iloc[i]):,}",
                           showarrow=True, arrowcolor=ui.GREY, ax=70, ay=-60, bgcolor=ui.SURFACE_2, bordercolor=ui.BORDER,
                           font=dict(size=11, color=ui.TEXT))
    ui.style(fig, 360, None, "flows per window")
    fig.update_xaxes(showticklabels=False)
    fig.update_layout(margin=dict(l=10, r=10, t=84, b=40), title_y=0.97, title_yanchor="top",
                      title=f"Traffic timeline · {len(w)} windows × ~{int(w['flows'].mean()):,} flows ({'true' if s.get('windows_by_true_type') else 'predicted'} type bands)")
    st.plotly_chart(fig, width="stretch", key="ov_timeline")


def _whatif_mini(c):
    presets = c_presets()
    with st.form("ov_wi", border=False):
        st.markdown("**What-If simulator** · real models")
        p = st.selectbox("Preset (typical flow from the data)", list(presets), index=list(presets).index("Typical injection"))
        base = presets[p]["row"].iloc[0]
        a, b, d = st.columns(3)
        proto = a.selectbox("Protocol", ["tcp", "udp", "icmp"], index=["tcp", "udp", "icmp"].index(base["proto"]))
        services = ["-", "dns", "http", "ssl", "ftp", "smb", "dce_rpc"]
        svc = b.selectbox("Service", services, index=services.index(base["service"]) if base["service"] in services else 0)
        states = sorted(c.data["conn_state"].unique())
        cs = d.selectbox("Conn. state", states, index=states.index(base["conn_state"]))
        a, b, d = st.columns(3)
        port = a.number_input("Dst port", 0, 65535, int(base["dst_port"]))
        sb = b.number_input("Src bytes", 0, 10**9, int(base["src_bytes"]))
        db = d.number_input("Dst bytes", 0, 10**9, int(base["dst_bytes"]))
        run = st.form_submit_button("Run simulation", type="primary", width="stretch")
    if run or "ov_wi_res" not in st.session_state:
        row = presets[p]["row"].copy()
        row[["proto", "service", "conn_state", "dst_port", "src_bytes", "dst_bytes"]] = [proto, svc, cs, port, sb, db]
        from src.whatif import keep_consistent
        row.iloc[0] = keep_consistent(row.iloc[0])
        st.session_state.ov_wi_res = score_flows(row, *c.models, c.threshold).iloc[0]
    r = st.session_state.ov_wi_res
    from src.scoring import risk_levels
    risk = risk_levels([r["p_attack"]], [r["anomaly_flag"]], c.threshold)[0]
    verdict, col = ("ATTACK", ui.CRITICAL) if r["pred_label"] else ("NORMAL", ui.GOOD)
    st.markdown(f'<div class="nid-pred"><div class="l">MODEL PREDICTION</div><div class="v" style="color:{col}">{verdict}</div>'
                f'<div class="d">P(attack) {r["p_attack"]:.3f} · type <b>{r["pred_type"]}</b> ({r["type_confidence"]:.0%}) · '
                f'anomaly {r["anomaly_score"]:.3f} → <b style="color:{ui.RISK_COLORS[risk]}">{risk} risk</b></div></div>',
                unsafe_allow_html=True)
    st.button("Open the full What-If simulator", icon=":material/science:", key="ov_wi_more", on_click=go,
              args=("What-If simulator",), width="stretch")


def c_presets():
    from src.ctx import load_presets
    return load_presets()


def _features(c):
    imp = pd.Series(c.R["feature_importance"]["multiclass"]).sort_values().tail(8)
    names = [n.replace("conn_state_", "conn_state = ") for n in imp.index]
    colors = [ui.AQUA if n in ENGINEERED else ui.BLUE for n in imp.index]
    fig = go_.Figure(go_.Bar(x=imp.values, y=names, orientation="h", marker_color=colors, text=[f"{v:.3f}" for v in imp.values],
                             textposition="outside", hovertemplate="%{y}: %{x:.3f}<extra></extra>"))
    ui.style(fig, 330, "impurity importance (attack-type RF)", None)
    fig.update_layout(title="Top predictive features · green = engineered by the team", margin=dict(l=10, r=30, t=46, b=10))
    fig.update_xaxes(range=[0, imp.max() * 1.25])
    st.plotly_chart(fig, width="stretch", key="ov_feat")


def _assistant_mini(c):
    st.markdown("**AI security assistant** · grounded in the project results")
    with st.form("ov_ask", border=False):
        q = st.text_input("Question", value=st.session_state.get("ov_q", "What is the recall for mitm attacks?"),
                          label_visibility="collapsed", placeholder="Ask about the data, models or your upload (English / عربي)")
        ask = st.form_submit_button("Ask", icon=":material/send:", width="stretch")
    if ask:
        from views.assistant import ask as ask_full
        st.session_state.ov_q = q
        st.session_state.ov_ans = ask_full(c, q)          # also kept in the assistant's chat history
    elif "ov_ans" not in st.session_state:
        from views.assistant import _assistant
        st.session_state.ov_ans = _assistant("v1", c.R, c.data, c.tp, c.V).answer(q, st.session_state.get("scored"))
    ans = st.session_state.ov_ans
    from views.common import md_html
    st.markdown(f'<div class="nid-answer">{md_html(ans.text)}<div class="ev">intent: {ans.intent} · evidence rows: '
                f'{0 if ans.evidence is None else len(ans.evidence)}</div></div>', unsafe_allow_html=True)
    st.button("Open the assistant", icon=":material/smart_toy:", key="ov_ai_more", on_click=go, args=("AI assistant",), width="stretch")


def _log(c, s):
    hot = pd.DataFrame(s["hot"])
    ui.panel_title("Intrusion log · highest-risk flows", "🛡️", "select rows → acknowledge · header search filters this table")
    if hot.empty:
        ui.note("No Critical or High risk flows in the data on screen.", "good")
        return
    src = "reference: source file" if c.score_res is None else f"upload: {c.score_res.file_name}"
    alerts = c.alerts.frame()
    al = alerts[alerts["source"] == src].set_index("row") if len(alerts) else pd.DataFrame()
    hot["status"] = hot["row_number"].map(lambda r: ("✓ acknowledged" if al.loc[r, "acknowledged"] else "new") if r in al.index else "—")
    f1, f2 = st.columns(2)
    risks = f1.multiselect("Risk", ["Critical", "High"], default=["Critical", "High"], key="ov_risk")
    types = f2.multiselect("Predicted type", sorted(hot["pred_type"].unique()), key="ov_types")
    view = hot[hot["risk_level"].isin(risks)]
    if types:
        view = view[view["pred_type"].isin(types)]
    view = search_filter(view)
    cols = ["row_number", "status", "risk_level", "pred_type", "type", "p_attack", "anomaly_score", "src_ip", "dst_ip", "proto",
            "service", "conn_state", "dst_port", "src_bytes", "dst_bytes"]
    view = view[[k for k in cols if k in view.columns]].reset_index(drop=True)
    ev = st.dataframe(view, width="stretch", hide_index=True, on_select="rerun", selection_mode="multi-row", key="ov_log",
                      column_config={"row_number": st.column_config.NumberColumn("row", format="%d"),
                                     "p_attack": st.column_config.ProgressColumn("P(attack)", min_value=0, max_value=1, format="%.3f"),
                                     "anomaly_score": st.column_config.NumberColumn("anomaly", format="%.3f"),
                                     "type": "true type", "risk_level": "risk", "pred_type": "predicted"})
    sel = [int(view.loc[i, "row_number"]) for i in ev.selection.rows] if ev and ev.selection else []
    b1, b2, b3 = st.columns([1.2, 1.2, 1])
    if b1.button(f"Acknowledge selected ({len(sel)})", icon=":material/done_all:", disabled=not sel, width="stretch", key="ov_ack"):
        ids = alerts[(alerts["source"] == src) & (alerts["row"].isin(sel))]["id"].tolist()
        st.toast(f"{c.alerts.acknowledge(ids)} alert(s) acknowledged", icon=":material/done_all:")
        st.rerun()
    b2.download_button("Export log CSV", view.to_csv(index=False).encode(), "intrusion_log.csv", "text/csv",
                       icon=":material/download:", width="stretch", key="ov_log_csv")
    b3.button("Alert center", icon=":material/notifications:", on_click=go, args=("Alert center",), width="stretch", key="ov_to_alerts")
    st.caption(f"{len(view)} of {len(hot)} flows shown · real rows from {s['title']} · IPs are for investigation only, never model inputs.")


def render(c):
    s = current_summary(c)
    top_bar(c, "Overview dashboard", "IoT network intrusion detection · TON_IoT · Random Forest + Isolation Forest")
    _status_strip(c, s)
    if c.score_res is None:
        st.caption("Showing the **reference scoring of the bundled source file** (precomputed with the same models). "
                   "Score your own file on *Score traffic* and this dashboard switches to it.")
    _kpis(c, s)
    a, b = st.columns([1.7, 1], gap="medium")
    with a:
        _timeline(c, s)
    with b:
        with st.container(border=True):
            _whatif_mini(c)
    a, b = st.columns([1, 1], gap="medium")
    with a:
        _features(c)
    with b:
        with st.container(border=True):
            _assistant_mini(c)
    _log(c, s)
