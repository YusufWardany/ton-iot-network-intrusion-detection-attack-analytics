"""IoT Network Intrusion Detection — AIE323 Data Mining Final Project (Project 4).

Run locally:  streamlit run app.py
Each page lives in views/<page>.py and receives the same context (models, data, settings, session objects).
"""
from __future__ import annotations

import importlib

import streamlit as st

from src import ui
from src.ctx import ICONS, PAGES, get_ctx

st.set_page_config(page_title="IoT Network Intrusion Detection", page_icon="🛡️", layout="wide")
ui.register_plotly_template()
ui.inject_css()

VIEWS = {"Overview dashboard": "overview", "Live traffic replay": "replay", "Score traffic": "score", "Alert center": "alerts",
         "Anomaly detection": "anomaly", "Attack-type classifier": "classifier", "What-If simulator": "whatif",
         "AI assistant": "assistant", "EDA & features": "eda_features", "Model performance": "performance",
         "Data export": "export", "Settings": "settings", "About & limitations": "about"}
assert set(VIEWS) == set(PAGES)

c = get_ctx()
st.session_state.setdefault("nav", PAGES[0])
st.session_state.setdefault("scored", None)

# ----------------------------------------------------------------------------- sidebar
with st.sidebar:
    ui.sidebar_brand()
    n_alerts = c.alerts.unacknowledged()

    def _label(p):
        return f"{ICONS[p]} {p}" + (f"  ·  **{n_alerts:,}**" if p == "Alert center" and n_alerts else "")

    page = st.radio("Navigate", PAGES, key="nav", format_func=_label, label_visibility="collapsed")
    st.markdown("&nbsp;")
    st.slider("Decision threshold · P(attack)", 0.05, 0.95, step=0.05, key="thr",
              help="A flow is flagged as an attack when the model's probability ≥ this value. Used by every page.")
    bm = c.R["binary"]["deployed_test_metrics"]
    sr = c.score_res
    rs = st.session_state.get("replay")
    ui.sidebar_status([
        ("Models", f'<span style="color:{ui.GOOD}">● loaded</span>'),
        ("Binary F1 (test)", f"{bm['f1']:.4f}"),
        ("Recall · false alarms", f"{bm['recall']:.2%} · {bm['false_alarm_rate']:.2%}"),
        ("Type macro-F1", f"{c.R['multiclass']['deployed_macro_f1']:.3f}"),
        ("Anomaly threshold", f"p{c.ano_pct} · {c.iso['threshold']:.3f}"),
        ("Last scoring", f"{sr.scored_rows:,} rows" if sr is not None else "—"),
        ("Live replay", ("● running" if rs.running else f"{rs.totals['flows']:,} flows") if rs is not None else "—"),
    ])
    st.caption("Predictions are statistical estimates from models trained on a lab test-bed; they support — not replace — "
               "an analyst's judgement.")

# ----------------------------------------------------------------------------- page
importlib.import_module(f"views.{VIEWS[page]}").render(c)
