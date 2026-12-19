"""Live traffic replay: real flows streamed through the real models, one tick per second."""
from __future__ import annotations

import pandas as pd
import plotly.graph_objects as go_
import streamlit as st

from src import ui
from src.ctx import replay_sources
from src.replay import ReplayState, step
from views.common import flow_line, top_bar


def _reset(src: str, start: int = 0):
    st.session_state.replay = ReplayState(source=src, position=int(start))


def render(c):
    top_bar(c, "Live traffic replay", "Real flows streamed through the deployed models (simulated time — the data has no timestamps)")
    sources = replay_sources()
    rs = c.replay
    a, b, d = st.columns([2.2, 1.6, 1.4])
    src = a.selectbox("Traffic source", list(sources), index=list(sources).index(rs.source) if rs.source in sources else 0,
                      key="w_replay_src")
    data = sources[src]
    if src != rs.source:
        _reset(src)
        rs = c.replay
    speed = b.select_slider("Speed (flows per second)", [5, 10, 20, 50, 100, 200],
                            value=st.session_state.get("replay_speed", 20), key="w_replay_speed",
                            on_change=lambda: st.session_state.update(replay_speed=st.session_state.w_replay_speed))
    start = d.number_input("Start at row", 0, len(data) - 1, int(rs.position), step=1000, key="w_replay_start",
                           help="The source file is ordered by attack phase: e.g. the benign phase starts near row 79,000.")
    b1, b2, b3, b4 = st.columns(4)
    if st.session_state.pop("replay_autostart", False):
        rs.running = True
    if b1.button("Start", icon=":material/play_arrow:", type="primary", width="stretch", disabled=rs.running):
        if start != rs.position and rs.tick == 0:
            rs.position = int(start)
        rs.running = True
        st.rerun()
    if b2.button("Pause", icon=":material/pause:", width="stretch", disabled=not rs.running):
        rs.running = False
        st.rerun()
    if b3.button("Step one second", icon=":material/skip_next:", width="stretch", disabled=rs.running):
        if rs.tick == 0:
            rs.position = int(start)
        step(rs, data, speed, c.models, c.threshold)
    if b4.button("Reset", icon=":material/restart_alt:", width="stretch"):
        _reset(src, start)
        st.rerun()

    @st.fragment(run_every=1.0 if rs.running else None)
    def live():
        r = st.session_state.replay
        if r.running:
            batch = step(r, data, speed, c.models, c.threshold)
            if batch is None:
                st.toast("Replay finished: end of the data reached", icon=":material/flag:")
                st.rerun(scope="app")
            else:
                crit = batch[batch["risk_level"] == "Critical"].sort_values("p_attack", ascending=False).head(3)
                for _, x in crit.iterrows():
                    c.alerts.add(source=f"replay: {src}", row=int(x["row_number"]), risk="Critical", pred_type=x["pred_type"],
                                 p_attack=x["p_attack"], anomaly_score=x["anomaly_score"], flow=x.to_dict(),
                                 true_type=x.get("type"))
        t = r.totals
        n = max(1, t["flows"])
        state = "● LIVE" if r.running else ("■ finished" if r.position >= len(data) else "❚❚ paused")
        ui.kpi_row([
            ui.kpi("Replay status", state, sub=f"tick {r.tick:,} · {speed} flows/s", status="good" if r.running else "neutral"),
            ui.kpi("Position", f"{r.position:,}", sub=f"of {len(data):,} rows ({r.position / len(data):.1%})", status="info"),
            ui.kpi("Flows scored", f"{t['flows']:,}", sub="this replay", status="info"),
            ui.kpi("Attacks flagged", f"{t['attacks']:,}", sub=f"{t['attacks'] / n:.1%}", status="critical"),
            ui.kpi("Critical risk", f"{t['critical']:,}", sub=f"anomalies {t['anomalies']:,}", status="serious"),
            ui.kpi("Unacknowledged alerts", f"{c.alerts.unacknowledged():,}", sub="Alert center", status="warning")])
        h = pd.DataFrame(r.history[-90:])
        x1, x2 = st.columns([2, 1])
        with x1:
            fig = go_.Figure()
            if len(h):
                fig.add_scatter(x=h["tick"], y=h["flows"], name="flows", mode="lines", line=dict(color=ui.GREY, width=1.5))
                fig.add_scatter(x=h["tick"], y=h["attacks"], name="attacks flagged", mode="lines", line=dict(color=ui.ORANGE, width=2.4),
                                fill="tozeroy", fillcolor="rgba(231,102,36,0.12)")
                fig.add_scatter(x=h["tick"], y=h["anomalies"], name="anomalies", mode="lines", line=dict(color=ui.BLUE, width=2, dash="dash"))
            ui.style(fig, 330, "tick (≈ 1 s)", "flows per tick")
            fig.update_layout(title="Live traffic · last 90 ticks", title_y=0.97, title_yanchor="top", margin=dict(t=84))
            st.plotly_chart(fig, width="stretch", key="rp_line")
        with x2:
            tc = pd.Series(r.type_counts).sort_values()
            fig = go_.Figure(go_.Bar(x=tc.values, y=tc.index, orientation="h", marker_color=ui.ORANGE))
            ui.style(fig, 330, "flagged flows", None)
            fig.update_layout(title="Attack types detected so far")
            st.plotly_chart(fig, width="stretch", key="rp_types")
        ui.panel_title("Live detection feed", "⚡", "newest first · top-3 highest-risk flows per tick")
        if r.feed:
            ui.console([{"ts": f"t{f['tick']:>4} row {f['row_number']:>7,}", "tag": f["risk_level"].upper(),
                         "color": ui.RISK_COLORS[f["risk_level"]], "text": flow_line(f)} for f in r.feed[:25]])
        else:
            ui.note("Press <b>Start</b> to stream flows through the models.", "info")

    live()
    st.caption("Each tick scores the next N real flows with the binary RF, the attack-type RF and the Isolation Forest. "
               "Critical flows (P(attack) ≥ 0.9 and anomalous) become alerts. Time is simulated: TON_IoT rows carry no timestamps.")
