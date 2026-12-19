"""Score traffic: chunked CSV/CSV.GZ scoring, results, risk triage, filters over all rows, flow detail + explanation,
session history, manual single-flow scoring."""
from __future__ import annotations

import datetime as dt
import hashlib
import io
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go_
import streamlit as st

from src import features as F
from src import ui
from src.ctx import ROOT, go, load_prepared
from src.scoring import read_scored_row, risk_levels, score_file
from src.whatif import score_flows
from views.common import explain_panel, flow_line, search_filter, top_bar


def compact_scored(res):
    t = pd.DataFrame({"p_attack": res.p_attack, "pred_label": (res.p_attack >= res.threshold).astype(int),
                      "pred_type": res.pred_type, "anomaly_flag": res.anomaly_flag})
    if res.y_type is not None:
        t["type"] = res.y_type
    return t[t["pred_type"] != ""]


def activate(c, res, fid, is_source):
    st.session_state.score_res = res
    st.session_state.score_id = fid
    st.session_state.score_is_source = is_source
    st.session_state.scored = compact_scored(res)


def clear_scoring():
    for k in ("score_res", "score_id", "score_is_source", "sc_detail"):
        st.session_state.pop(k, None)
    st.session_state.scored = None


def _upload_tab(c):
    thr = c.threshold
    with st.form("score_form", clear_on_submit=False):
        up = st.file_uploader("CSV / CSV.GZ file", type=["csv", "gz"])
        cA, cB = st.columns(2)
        chunk = cA.select_slider("Chunk size (rows)", [10_000, 20_000, 25_000, 50_000], value=st.session_state.get("chunk", 25_000))
        use_demo = cB.checkbox("Use the bundled 600-row labelled demo file instead")
        go_score = st.form_submit_button("Score uploaded file", icon=":material/play_arrow:", type="primary")
    c1, c2, c3 = st.columns([1, 1, 2])
    if c1.button("Clear current result", icon=":material/delete:", width="stretch"):
        clear_scoring()
        st.toast("Result cleared — the dashboard shows the reference scoring again", icon=":material/delete:")
        st.rerun()
    c2.download_button("300-row sample CSV", (ROOT / "artifacts/sample_upload.csv").read_bytes(), "sample_upload.csv", "text/csv",
                       icon=":material/download:", width="stretch")
    with st.expander("Required columns (33) — extra columns such as IPs or labels are kept in the output but never used by the models"):
        st.code(", ".join(F.REQUIRED_INPUT_COLS))
    if go_score:
        raw_bytes, src = None, None
        if use_demo:
            src, name, fid = ROOT / "artifacts/demo_flows.csv", "demo_flows.csv", "demo"
        elif up is None:
            st.warning("Choose a file first (or tick the demo option).")
        else:
            raw_bytes = up.getvalue()
            fid = hashlib.sha256(raw_bytes).hexdigest()
            src, name = io.BytesIO(raw_bytes), up.name
        if src is not None:
            key = (fid, chunk, thr, c.ano_pct)
            done = next((h for h in c.history if h["key"] == key), None)
            if done is not None:
                activate(c, done["res"], key, done["is_source"])
                st.info("This exact file was already scored with these settings — showing the stored result.")
            else:
                bar = st.progress(0.0, text="Starting…")
                est = 600 if not raw_bytes else max(1, len(raw_bytes) * (8 if raw_bytes[:2] == b"\x1f\x8b" else 1) // 140)
                out_dir = Path(tempfile.gettempdir()) / "nid_scoring" / (fid[:16] + f"_{len(c.history)}")
                try:
                    res = score_file(src, name, *c.models, out_dir, threshold=thr, chunksize=chunk,
                                     preview_rows=st.session_state.get("preview_rows", 1000),
                                     progress=lambda n, msg: bar.progress(min(0.99, n / est), text=msg))
                except Exception as e:  # noqa: BLE001
                    res = None
                    st.error(f"Could not read/score the file: {type(e).__name__}: {e}")
                bar.empty()
                if res is not None and res.fatal_error:
                    st.error(res.fatal_error)
                elif res is not None:
                    is_source = fid == load_prepared().source_sha256
                    activate(c, res, key, is_source)
                    c.history.insert(0, {"key": key, "res": res, "is_source": is_source, "time": dt.datetime.now().strftime("%H:%M:%S")})
                    del c.history[st.session_state.get("history_max", 3):]
                    n_al = c.alerts.add_frame(res.hot, f"upload: {res.file_name}") if res.hot is not None else 0
                    st.toast(f"Scored {res.scored_rows:,} flows in {res.seconds:.1f} s · {n_al} new alerts", icon=":material/task_alt:")

    if c.history:
        opts = [f"{h['time']} · {h['res'].file_name} · {h['res'].scored_rows:,} rows · thr {h['key'][2]:.2f}" for h in c.history]
        cur = next((i for i, h in enumerate(c.history) if h["res"] is c.score_res), 0)
        pick = st.selectbox("Session history (switch between scored files)", range(len(opts)), format_func=lambda i: opts[i], index=cur)
        if c.history[pick]["res"] is not c.score_res:
            activate(c, c.history[pick]["res"], c.history[pick]["key"], c.history[pick]["is_source"])
            st.rerun()

    res = c.score_res
    if res is None:
        return
    _results(c, res)


def _results(c, res):
    thr = c.threshold
    cnt = res.counts(thr)
    ui.panel_title(f"Results — {res.file_name}", "📡",
                   f"{res.file_size_bytes / 1e6:.1f} MB · {res.n_chunks} chunks × {res.chunksize:,} · {res.seconds:.1f} s")
    ok_all = res.failed_rows == 0
    ui.kpi_row([
        ui.kpi("Input rows", f"{res.total_rows:,}", sub="read in chunks", status="info"),
        ui.kpi("Scored rows", f"{res.scored_rows:,}", sub=f"{res.failed_rows:,} failed", status="good" if ok_all else "critical"),
        ui.kpi("Predicted normal", f"{cnt['normal']:,}", sub=f"{cnt['normal'] / max(1, res.scored_rows):.1%}", status="good"),
        ui.kpi("Predicted attack", f"{cnt['attack']:,}", sub=f"{cnt['attack'] / max(1, res.scored_rows):.1%} · threshold {thr:.2f}",
               status="critical"),
        ui.kpi("Anomalies", f"{cnt['anomalies']:,}", sub="Isolation Forest", status="warning"),
        ui.kpi("Status", "Complete" if ok_all else "Partial", sub="✓ all chunks scored" if ok_all else "see errors below",
               status="good" if ok_all else "serious")])
    rd = res.risk_distribution(thr)
    rcols = {"Critical": "critical", "High": "serious", "Medium": "warning", "Low": "good"}
    ui.panel_title("Risk triage", "🚨", "Critical = P(attack) ≥ 0.9 and anomalous · High = P ≥ 0.9 or (flagged and anomalous) · "
                                       "Medium = flagged or anomalous")
    ui.kpi_row([ui.kpi(f"{lvl} risk", f"{int(n):,}", sub=f"{n / max(1, rd.sum()):.1%} of scored flows", status=rcols[lvl])
                for lvl, n in rd.items()], cols=4)
    for w, n in res.warnings.items():
        st.warning(f"{n:,} {w}")
    for ce in res.chunk_errors:
        st.error(f"Chunk {ce['chunk']} (rows {ce['first_row']:,}–{ce['first_row'] + ce['rows'] - 1:,}) failed: {ce['error']}. "
                 "Those rows are kept in the output with score_status = failed.")
    gt = res.ground_truth_metrics(thr, classes=c.mul_model.classes_)
    if gt:
        if st.session_state.get("score_is_source"):
            st.warning("This is the project's own dataset: ~80% of its unique rows were used for training, so these numbers are "
                       "**not** test performance. Held-out test metrics are on *Model performance*.")
        g = st.columns(5)
        if "binary" in gt:
            b = gt["binary"]
            g[0].metric("Precision", f"{b['precision']:.4f}")
            g[1].metric("Recall", f"{b['recall']:.4f}")
            g[2].metric("False alarms", f"{b['FP']:,}", f"{b['false_alarm_rate']:.2%}", delta_color="off")
            g[3].metric("Missed attacks", f"{b['FN']:,}")
        if "multiclass" in gt:
            g[4].metric("Type accuracy", f"{gt['multiclass']['accuracy']:.4f}", f"macro-F1 {gt['multiclass']['macro_f1']:.4f}", delta_color="off")
    else:
        st.caption("No valid ground-truth columns in this file → only prediction summaries are shown (no accuracy is computed).")
    c1, c2 = st.columns(2)
    vc = res.type_distribution()
    fig = px.bar(x=vc.index, y=vc.values, color=vc.index, color_discrete_map={t: ui.type_color(t) for t in vc.index},
                 title="Predicted attack type", labels={"x": "predicted type", "y": "flows"})
    c1.plotly_chart(ui.style(fig).update_layout(showlegend=False), width="stretch")
    hist = np.histogram(res.p_attack[~np.isnan(res.p_attack)], bins=40, range=(0, 1))
    mids = (hist[1][:-1] + hist[1][1:]) / 2
    fig = go_.Figure(go_.Bar(x=mids, y=np.where(hist[0] > 0, hist[0], np.nan), width=0.024,
                             marker_color=[ui.BLUE if v < thr else ui.ORANGE for v in mids],
                             hovertemplate="P %{x:.3f}: %{y:,} flows<extra></extra>"))
    fig.add_vline(x=thr, line_dash="dash", line_color=ui.ORANGE, annotation_text=f"threshold {thr}")
    fig.update_layout(title="Distribution of P(attack) (log scale)", xaxis_title="P(attack)", yaxis_title="flows", bargap=0.05)
    fig.update_xaxes(range=[-0.02, 1.02])
    fig.update_yaxes(type="log")
    c2.plotly_chart(ui.style(fig), width="stretch")

    hot = res.hot if res.hot is not None else pd.DataFrame()
    if len(hot) and res.threshold != thr:
        hot = hot.assign(risk_level=risk_levels(hot["p_attack"].values, hot["anomaly_flag"].values, thr))
        hot = hot[hot["risk_level"].isin(["Critical", "High"])]
    ui.panel_title("Detection feed", "⚡", f"top-risk flows per predicted type, across all {res.total_rows:,} rows")
    if len(hot):
        ui.console([{"ts": f"row {int(r['row_number']):>7,}", "tag": r["risk_level"].upper(), "color": ui.RISK_COLORS[r["risk_level"]],
                     "text": flow_line(r.to_dict())} for _, r in hot.iterrows()])
    else:
        ui.note("No Critical or High risk flows in this file.", "good")

    _explorer(c, res)

    if res.csv_path and Path(res.csv_path).exists():
        d1, d2 = st.columns(2)
        stem = Path(res.csv_path).name
        d1.download_button(f"Full scored CSV ({Path(res.csv_path).stat().st_size / 1e6:.1f} MB)", data=lambda p=res.csv_path: open(p, "rb"),
                           file_name=stem, mime="text/csv", key="dl_csv", icon=":material/download:", width="stretch")
        d2.download_button(f"Compressed CSV.GZ ({Path(res.gz_path).stat().st_size / 1e6:.1f} MB)", data=lambda p=res.gz_path: open(p, "rb"),
                           file_name=stem + ".gz", mime="application/gzip", key="dl_gz", icon=":material/folder_zip:", width="stretch")
        st.caption(f"`pred_label`/`risk_level` in the file use the threshold at scoring time ({res.threshold}); `p_attack` is included "
                   "so any other threshold can be applied.")


def _explorer(c, res):
    """Filter ALL scored rows (slim in-memory index), select one → full detail from disk + explanation."""
    idx = res.index
    if idx is None:
        return
    thr = c.threshold
    ui.panel_title("Flow explorer", "🔎", f"filter all {len(idx):,} scored rows · select a row to investigate")
    f1, f2, f3, f4 = st.columns(4)
    risk = f1.multiselect("Risk", ["Critical", "High", "Medium", "Low"], default=["Critical", "High"], key="sx_risk")
    types = f2.multiselect("Predicted type", sorted(map(str, idx["pred_type"].dropna().unique())), key="sx_type")
    protos = f3.multiselect("Protocol", sorted(map(str, idx["proto"].dropna().unique())) if "proto" in idx else [], key="sx_proto")
    port = f4.text_input("Destination port(s)", key="sx_port", placeholder="e.g. 80, 445")
    rl = pd.Series(risk_levels(idx["p_attack"].values, idx["anomaly_flag"].values, thr), index=idx.index)
    m = rl.isin(risk).values
    if types:
        m &= idx["pred_type"].astype(str).isin(types).values
    if protos:
        m &= idx["proto"].astype(str).isin(protos).values
    ports = [int(p) for p in port.replace(" ", "").split(",") if p.isdigit()]
    if ports and "dst_port" in idx:
        m &= idx["dst_port"].isin(ports).values
    v = idx[m].assign(risk_level=rl[m].values)
    v = search_filter(v.head(20_000))
    shown = v.sort_values("p_attack", ascending=False).head(500)
    cols = [k for k in ["row_number", "risk_level", "pred_type", "type", "p_attack", "anomaly_score", "src_ip", "dst_ip", "proto", "service",
                        "conn_state", "dst_port", "src_bytes", "dst_bytes"] if k in shown.columns]
    shown = shown[cols].reset_index(drop=True)
    ev = st.dataframe(shown, width="stretch", hide_index=True, on_select="rerun", selection_mode="single-row", key="sx_table", height=320,
                      column_config={"row_number": st.column_config.NumberColumn("row", format="%d"),
                                     "p_attack": st.column_config.ProgressColumn("P(attack)", min_value=0, max_value=1, format="%.3f"),
                                     "anomaly_score": st.column_config.NumberColumn("anomaly", format="%.3f"),
                                     "type": "true type", "pred_type": "predicted", "risk_level": "risk"})
    st.caption(f"{int(m.sum()):,} rows match the filters · top {len(shown):,} by P(attack) shown.")
    if ev and ev.selection and ev.selection.rows:
        rn = int(shown.loc[ev.selection.rows[0], "row_number"])
        full = read_scored_row(res.csv_path, rn)
        ui.panel_title(f"Flow detail — row {rn:,}", "🧾", res.file_name)
        st.dataframe(full.to_frame("value").T, width="stretch", hide_index=True)
        explain_panel(c, full.to_frame().T, key=f"sx_{rn}")


def _manual_tab(c):
    st.write("Start from a real test flow of a chosen type, edit any field, and score it.")
    base_type = st.selectbox("Start from a flow of type", c.type_order, key="man_t")
    cand = c.demo[c.demo["type"] == base_type].reset_index(drop=True)
    i = st.number_input("Example #", 0, len(cand) - 1, 0, key="man_i")
    row = cand.iloc[int(i)]
    with st.form("manual"):
        m1, m2, m3 = st.columns(3)
        vals = {"proto": m1.selectbox("proto", ["tcp", "udp", "icmp"], index=["tcp", "udp", "icmp"].index(row["proto"]))}
        services = ["-", "dns", "http", "ssl", "dce_rpc", "smb", "ftp", "smb;gssapi", "gssapi"]
        vals["service"] = m2.selectbox("service", services, index=services.index(row["service"]) if row["service"] in services else 0)
        states = sorted(c.data["conn_state"].unique())
        vals["conn_state"] = m3.selectbox("conn_state", states, index=states.index(row["conn_state"]))
        for j, col in enumerate(["dst_port", "duration", "src_bytes", "dst_bytes", "src_pkts", "dst_pkts", "src_ip_bytes", "dst_ip_bytes",
                                 "missed_bytes"]):
            target = [m1, m2, m3][j % 3]
            vals[col] = (target.number_input(col, 0.0, 1e6, float(row[col]), format="%.6f") if col == "duration"
                         else target.number_input(col, 0, 10**9, int(row[col])))
        go_btn = st.form_submit_button("Score this flow", icon=":material/play_arrow:", type="primary")
    if go_btn:
        one = row.to_frame().T.copy()
        for k2, v in vals.items():
            one[k2] = v
        clean, errors, _ = F.validate_input(one)
        if errors:
            st.error("; ".join(errors))
            return
        st.session_state.man_res = clean
    clean = st.session_state.get("man_res")
    if clean is None:
        return
    s = score_flows(clean, *c.models, c.threshold).iloc[0]
    r1, r2, r3 = st.columns(3)
    r1.metric("P(attack)", f"{s['p_attack']:.3f}", "ATTACK" if s["pred_label"] else "normal", delta_color="off")
    r2.metric("Predicted type", s["pred_type"], f"confidence {s['type_confidence']:.2f}", delta_color="off")
    r3.metric("Anomaly score", f"{s['anomaly_score']:.3f}", "anomalous" if s["anomaly_flag"] else "within normal range", delta_color="off")
    explain_panel(c, clean.drop(columns=[k for k in ("label", "type") if k in clean.columns]), key="man")


def render(c):
    top_bar(c, "Score traffic", "Chunked scoring of CSV / CSV.GZ files of any size with the deployed pipelines")
    st.write("The file is processed in chunks with the **saved** pipelines (nothing is re-fitted on your data): binary detector → "
             "P(attack), attack-type model → type, Isolation Forest → anomaly flag. Labels in the file are kept apart from the models.")
    t1, t2 = st.tabs(["File upload (chunked)", "Manual single flow"])
    with t1:
        _upload_tab(c)
    with t2:
        _manual_tab(c)
