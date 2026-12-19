"""Settings: anomaly threshold, scoring defaults, replay speed, session reset. Every option changes real behaviour."""
from __future__ import annotations

import pandas as pd
import streamlit as st

from src import ui
from src.alerts import AlertStore
from src.ctx import DEFAULTS
from views.common import top_bar


def _persist(k):
    """Settings widgets use their own keys (w_*); Streamlit drops widget keys when the page is left, so the value is
    copied to a persistent key that every page reads."""
    st.session_state[k] = st.session_state[f"w_{k}"]


def _w(fn, label, k, *a, **kw):
    return fn(label, *a, value=st.session_state[k], key=f"w_{k}", on_change=_persist, args=(k,), **kw)


def _reset_settings():
    for k, v in DEFAULTS.items():
        st.session_state[k] = v
        st.session_state.pop(f"w_{k}", None)
    st.toast("Settings reset to defaults", icon=":material/restart_alt:")


def _reset_alerts():
    st.session_state.alerts = AlertStore()
    st.toast("Alert center cleared (session only)", icon=":material/delete:")


def _clear_history():
    st.session_state.history = []
    for k in ("score_res", "score_id", "score_is_source"):
        st.session_state.pop(k, None)
    st.session_state.scored = None
    st.toast("Scoring history cleared", icon=":material/delete:")


def render(c):
    top_bar(c, "Settings", "Detection settings and session controls — applied to every page immediately")
    S = c.S
    with st.container(border=True):
        st.markdown("#### Anomaly detector threshold")
        tm = pd.DataFrame(S["iso_test_metrics"]).T
        opts = list(S["iso_percentiles"])
        _w(st.select_slider, "Flag a flow as anomalous when its Isolation-Forest score is above this percentile of NORMAL training traffic",
           "ano_pct", opts, format_func=lambda p: f"p{p}")
        cur = tm.loc[c.ano_pct]
        k = st.columns(4)
        k[0].metric("Score threshold", f"{cur['threshold']:.4f}")
        k[1].metric("Recall (test)", f"{cur['recall']:.2%}")
        k[2].metric("False-alarm rate (test)", f"{cur['false_alarm_rate']:.2%}")
        k[3].metric("Test flows flagged", f"{cur['flagged_pct']:.1f}%")
        st.dataframe(tm.rename_axis("percentile").reset_index().assign(percentile=lambda d: "p" + d["percentile"]),
                     width="stretch", hide_index=True)
        st.caption(f"Computed on the {S['test_rows']:,} held-out test flows (scripts/precompute_dashboard.py). p90 is the deployed default. "
                   "The new setting is used by scoring, replay, What-If and the risk levels; already-scored files keep the setting they were scored with.")
    with st.container(border=True):
        st.markdown("#### Attack decision threshold")
        st.markdown(f"Current value: **{c.threshold:.2f}** — change it with the slider in the sidebar (used by every page), "
                    "or test a value first in *What-If ▸ Decision threshold* and apply it from there.")
    with st.container(border=True):
        st.markdown("#### Scoring & replay defaults")
        a, b, d = st.columns(3)
        with a:
            _w(st.select_slider, "Chunk size for file scoring (rows)", "chunk", [10_000, 20_000, 25_000, 50_000])
        with b:
            _w(st.select_slider, "Preview rows kept in memory", "preview_rows", [200, 500, 1000, 2000, 5000])
        with d:
            _w(st.select_slider, "Replay speed (flows per second)", "replay_speed", [5, 10, 20, 50, 100, 200])
        _w(st.select_slider, "Scored files kept in session history", "history_max", [1, 2, 3, 5])
    with st.container(border=True):
        st.markdown("#### Session")
        a, b, d = st.columns(3)
        a.button("Reset settings to defaults", icon=":material/restart_alt:", on_click=_reset_settings, width="stretch")
        b.button(f"Clear alerts ({len(c.alerts.items):,})", icon=":material/notifications_off:", on_click=_reset_alerts, width="stretch")
        d.button(f"Clear scoring history ({len(c.history)})", icon=":material/delete_sweep:", on_click=_clear_history, width="stretch")
        st.caption("Everything is stored in this browser session only — nothing is written to a database.")
