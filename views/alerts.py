"""Alert center: every Critical/High flow found while scoring or replaying, acknowledged by the analyst."""
from __future__ import annotations

import pandas as pd
import streamlit as st

from src import ui
from src.ctx import load_raw, replay_sources
from src.scoring import read_scored_row
from views.common import explain_panel, search_filter, top_bar


def _raw_row(c, alert: dict) -> pd.DataFrame | None:
    src, row = alert["source"], int(alert["row"])
    try:
        if src.startswith("reference"):
            return load_raw().iloc[[row]]
        if src.startswith("replay: "):
            return replay_sources()[src[len("replay: "):]].iloc[[row]]
        if src.startswith("upload: "):
            name = src[len("upload: "):]
            for res in [c.score_res] + [h["res"] for h in c.history]:
                if res is not None and res.file_name == name and res.csv_path:
                    return read_scored_row(res.csv_path, row).to_frame().T
    except Exception:  # noqa: BLE001
        return None
    return None


def render(c):
    top_bar(c, "Alert center", "Critical and High risk flows from scoring and replay · acknowledge, investigate, export")
    df = c.alerts.frame()
    n_un = int((~df["acknowledged"]).sum()) if len(df) else 0
    ui.kpi_row([
        ui.kpi("Alerts", f"{len(df):,}", sub="this session", status="info"),
        ui.kpi("Unacknowledged", f"{n_un:,}", sub="need review", status="critical" if n_un else "good"),
        ui.kpi("Critical", f"{int((df['risk'] == 'Critical').sum()) if len(df) else 0:,}", sub="P ≥ 0.9 and anomalous", status="critical"),
        ui.kpi("Sources", f"{df['source'].nunique() if len(df) else 0}", sub="scoring / replay", status="neutral")])
    if df.empty:
        ui.note("No alerts yet. Score a file or run the live replay.", "info")
        return
    f1, f2, f3, f4 = st.columns(4)
    status = f1.selectbox("Status", ["All", "New", "Acknowledged"], key="al_status")
    risk = f2.multiselect("Risk", ["Critical", "High"], default=["Critical", "High"], key="al_risk")
    types = f3.multiselect("Predicted type", sorted(df["pred_type"].unique()), key="al_type")
    srcs = f4.multiselect("Source", sorted(df["source"].unique()), key="al_src")
    v = df[df["risk"].isin(risk)]
    if status == "New":
        v = v[~v["acknowledged"]]
    elif status == "Acknowledged":
        v = v[v["acknowledged"]]
    if types:
        v = v[v["pred_type"].isin(types)]
    if srcs:
        v = v[v["source"].isin(srcs)]
    v = search_filter(v).sort_values(["acknowledged", "id"], ascending=[True, False]).reset_index(drop=True)
    if st.session_state.get("q"):
        st.caption(f"Header search: “{st.session_state.q}”")
    ev = st.dataframe(v.drop(columns=["action"]), width="stretch", hide_index=True, on_select="rerun", selection_mode="multi-row",
                      key="al_table", height=min(420, 38 + 35 * len(v)),
                      column_config={"p_attack": st.column_config.ProgressColumn("P(attack)", min_value=0, max_value=1, format="%.3f"),
                                     "acknowledged": st.column_config.CheckboxColumn("ack"), "true_type": "true type",
                                     "pred_type": "predicted"})
    sel = list(v.loc[ev.selection.rows, "id"]) if ev and ev.selection and ev.selection.rows else []
    b1, b2, b3 = st.columns(3)
    if b1.button(f"Acknowledge selected ({len(sel)})", icon=":material/done:", disabled=not sel, width="stretch", type="primary"):
        st.toast(f"{c.alerts.acknowledge(sel)} alert(s) acknowledged", icon=":material/done:")
        st.rerun()
    new_ids = list(v.loc[~v["acknowledged"], "id"])
    if b2.button(f"Acknowledge all shown ({len(new_ids)})", icon=":material/done_all:", disabled=not new_ids, width="stretch"):
        st.toast(f"{c.alerts.acknowledge(new_ids)} alert(s) acknowledged", icon=":material/done_all:")
        st.rerun()
    b3.download_button("Export alerts CSV", v.to_csv(index=False).encode(), "alerts.csv", "text/csv", icon=":material/download:",
                       width="stretch")
    st.caption(f"{len(v):,} of {len(df):,} alerts shown. Alerts can be acknowledged but never edited or deleted, so the record stays auditable.")
    if len(sel) == 1:
        a = v[v["id"] == sel[0]].iloc[0].to_dict()
        ui.panel_title(f"Investigate alert #{a['id']} — {a['pred_type']} ({a['risk']})", "🔍", a["source"])
        row = _raw_row(c, a)
        if row is None:
            ui.note("The original flow is no longer available in this session (the scored file was cleared).", "warning")
        else:
            show = [k for k in ["src_ip", "dst_ip", "proto", "service", "conn_state", "dst_port", "duration", "src_bytes",
                                "dst_bytes", "src_pkts", "dst_pkts"] if k in row.columns]
            st.dataframe(row[show], hide_index=True, width="stretch")
            explain_panel(c, row, key=f"al_{a['id']}")
    elif len(sel) > 1:
        st.caption("Select exactly one alert to investigate it.")
