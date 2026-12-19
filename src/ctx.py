"""Shared app state: cached loaders, settings, session objects and navigation helpers.

Every page module receives the same `Ctx`, so models, data and settings are loaded once and every page
reads the same threshold / anomaly setting / alerts / scoring result.
"""
from __future__ import annotations

import json
import tempfile
from dataclasses import dataclass
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

from src import data_prep as D
from src import eda as E
from src.alerts import AlertStore
from src.replay import ReplayState
from src.whatif import type_presets

ROOT = Path(__file__).resolve().parents[1]

PAGES = ["Overview dashboard", "Live traffic replay", "Score traffic", "Alert center", "Anomaly detection",
         "Attack-type classifier", "What-If simulator", "AI assistant", "EDA & features", "Model performance",
         "Data export", "Settings", "About & limitations"]
ICONS = {"Overview dashboard": ":material/dashboard:", "Live traffic replay": ":material/sensors:",
         "Score traffic": ":material/upload_file:", "Alert center": ":material/notifications:",
         "Anomaly detection": ":material/warning:", "Attack-type classifier": ":material/account_tree:",
         "What-If simulator": ":material/science:", "AI assistant": ":material/smart_toy:",
         "EDA & features": ":material/insights:", "Model performance": ":material/monitoring:",
         "Data export": ":material/database:", "Settings": ":material/settings:", "About & limitations": ":material/info:"}
DEFAULTS = {"thr": 0.50, "ano_pct": "90", "chunk": 25_000, "preview_rows": 1000, "replay_speed": 20, "history_max": 3}


# ----------------------------------------------------------------------------- cached loaders
@st.cache_resource(show_spinner="Loading trained models…")
def load_models():
    return tuple(joblib.load(ROOT / f"models/{n}.joblib") for n in ("binary_model", "multiclass_model", "isolation_forest"))


@st.cache_data(show_spinner=False)
def _json(name):
    p = ROOT / "artifacts" / name
    return json.loads(p.read_text()) if p.exists() else None


@st.cache_data(show_spinner="Loading dataset…")
def load_raw():
    return D.load_raw(D.DEFAULT_SOURCE)


@st.cache_data(show_spinner=False)
def load_data():
    return load_raw().drop_duplicates().reset_index(drop=True)


@st.cache_data(show_spinner=False)
def load_csv(name):
    return pd.read_csv(ROOT / "artifacts" / name, low_memory=False)


@st.cache_resource(show_spinner="Preparing the cleaned dataset (exact de-duplication, schema checks)…")
def load_prepared():
    return D.prepare(D.DEFAULT_SOURCE)


@st.cache_resource(show_spinner=False)
def load_presets():
    return type_presets(load_data())


@st.cache_data(show_spinner=False)
def replay_sources():
    """Two real replay streams: the source file in its original order, and the held-out test set (shuffled split order)."""
    raw = load_raw()
    P = load_prepared()
    _, te = D.aie323_split(P.cleaned)
    test = P.cleaned.iloc[te].drop(columns=["row_id"]).reset_index(drop=True)
    return {"Source file (original order)": raw, "Held-out test set (unseen by the models)": test}


@st.cache_resource(show_spinner="Building the 12 EDA figures…")
def eda_figures():
    raw = load_raw()
    df = raw.drop_duplicates().reset_index(drop=True)
    o = E.type_order(df)
    figs, facts = {}, {}
    figs["fig1"], facts["fig1"] = E.fig1_placeholders(raw)
    figs["fig2a"], figs["fig2b"], facts["fig2"] = E.fig2_targets(df)
    figs["fig3"], facts["fig3"] = E.fig3_protocol(df, o)
    figs["fig4"], facts["fig4"] = E.fig4_service(df, o)
    figs["fig5"], facts["fig5"] = E.fig5_conn_state(df, o)
    figs["fig6"], facts["fig6"] = E.fig6_7_box(df, "duration", o, 6)
    figs["fig7"], facts["fig7"] = E.fig6_7_box(df, "src_ip_bytes", o, 7)
    figs["fig8"], facts["fig8"] = E.fig8_scatter(df)
    figs["fig9"], facts["fig9"] = E.fig9_ports(df, o)
    figs["fig10"], facts["fig10"] = E.fig10_corr(df)
    figs["fig11"], facts["fig11"] = E.fig11_zero_payload(df, o)
    figs["fig12"], facts["fig12"] = E.fig12_dns(df, o)
    return figs, facts


@st.cache_resource(show_spinner="Building the AIE323 export package…")
def aie323_zip_path(sha: str, n_encoded: int) -> str:
    return str(D.aie323_export_zip(load_prepared(), n_encoded=n_encoded,
                                   dest=Path(tempfile.gettempdir()) / f"aie323_training_export_{sha[:12]}.zip"))


# ----------------------------------------------------------------------------- context
@dataclass
class Ctx:
    bin_model: object
    mul_model: object
    iso_saved: dict
    R: dict
    V: dict | None
    S: dict                     # reference scoring summary of the source file (dashboard)
    data: pd.DataFrame          # de-duplicated source data
    tp: pd.DataFrame            # saved test predictions of the deployed models
    demo: pd.DataFrame
    type_order: list

    # ---- settings (session) ----
    @property
    def threshold(self) -> float:
        return float(st.session_state.get("thr", DEFAULTS["thr"]))

    @property
    def ano_pct(self) -> str:
        return st.session_state.get("ano_pct", DEFAULTS["ano_pct"])

    @property
    def iso(self) -> dict:
        """Isolation Forest with the anomaly threshold chosen in Settings (percentile of normal training scores)."""
        t = self.S.get("iso_percentiles", {}).get(self.ano_pct, self.iso_saved["threshold"])
        return {"pipe": self.iso_saved["pipe"], "threshold": float(t)}

    @property
    def models(self):
        return self.bin_model, self.mul_model, self.iso

    # ---- session objects ----
    @property
    def alerts(self) -> AlertStore:
        if "alerts" not in st.session_state:
            st.session_state.alerts = AlertStore()
            st.session_state.alerts.add_frame(pd.DataFrame(self.S["hot"]), "reference: source file")
        return st.session_state.alerts

    @property
    def replay(self) -> ReplayState:
        if "replay" not in st.session_state:
            st.session_state.replay = ReplayState()
        return st.session_state.replay

    @property
    def score_res(self):
        return st.session_state.get("score_res")

    @property
    def history(self) -> list:
        return st.session_state.setdefault("history", [])


def get_ctx() -> Ctx:
    b, m, i = load_models()
    R = _json("project_results.json")
    S = _json("dashboard_summary.json")
    if R is None or S is None:
        st.error("Missing artifacts: run notebook 01 and `python scripts/precompute_dashboard.py`.")
        st.stop()
    for k, v in DEFAULTS.items():
        st.session_state.setdefault(k, v)
    return Ctx(b, m, i, R, _json("model_versions.json"), S, load_data(), load_csv("test_predictions.csv.gz"),
               load_csv("demo_flows.csv"), R["multiclass"]["labels"])


def go(page: str, **state):
    """Button callback: switch page (and optionally set other session values)."""
    st.session_state.nav = page
    for k, v in state.items():
        st.session_state[k] = v
