"""Widgets shared by all pages: header bar (search + alert bell), threat level, current scoring summary."""
from __future__ import annotations

import html
import re

import numpy as np
import pandas as pd
import streamlit as st

from src import ui
from src.ctx import ICONS, go
from src.report import build_report, reference_summary

FILTER_PAGES = ("Overview dashboard", "Alert center", "Score traffic")


def _search_changed():
    if st.session_state.get("q") and st.session_state.get("nav") not in FILTER_PAGES:
        st.session_state.nav = "Alert center"


def top_bar(c, title: str, subtitle: str, extra_pills: list[str] | None = None):
    left, mid, right = st.columns([6.2, 2.6, 1.1], vertical_alignment="center")
    with left:
        pills = [ui.pill("Models online", "good", live=True), ui.pill(f"Threshold {c.threshold:.2f}", "info"),
                 ui.pill(f"Anomaly p{c.ano_pct}", "warning")] + (extra_pills or [])
        ui.header("", title, subtitle, pills, icon_html=_icon_svg(title))
    with mid:
        st.text_input("Search", key="q", placeholder="Search flows: IP, port, type, risk…", label_visibility="collapsed",
                      on_change=_search_changed)
    with right:
        n = c.alerts.unacknowledged()
        st.button(f"{n:,}", icon=":material/notifications:", key=f"bell_{title}", width="stretch",
                  help=f"{n:,} unacknowledged alerts — open the Alert center", on_click=go, args=("Alert center",),
                  type="primary" if n else "secondary")


def _icon_svg(title: str) -> str:
    name = ICONS.get(title, ":material/shield:").split("/")[1].strip(":")
    return f'<span class="material-symbols-rounded" style="font-size:24px;color:{ui.ACCENT}">{name}</span>'


def search_filter(df: pd.DataFrame, cols=None) -> pd.DataFrame:
    """Apply the header search box (case-insensitive, all tokens must match somewhere in the row)."""
    q = (st.session_state.get("q") or "").strip().lower()
    if not q or df.empty:
        return df
    cols = cols or list(df.columns)
    hay = df[cols].astype(str).apply(lambda r: " ".join(r).lower(), axis=1)
    mask = np.ones(len(df), dtype=bool)
    for tok in q.split():
        mask &= hay.str.contains(re.escape(tok), regex=True).values
    return df[mask]


def threat_level(attack_share: float) -> tuple[str, str]:
    """Documented rule: share of scored flows predicted as attacks."""
    if attack_share < 0.05:
        return "Low", "good"
    if attack_share < 0.20:
        return "Guarded", "info"
    if attack_share < 0.50:
        return "Elevated", "warning"
    return "High", "serious"


THREAT_RULE = "Threat level = share of scored flows predicted as attacks: Low < 5% · Guarded < 20% · Elevated < 50% · High ≥ 50%."


def _windows_from_index(idx: pd.DataFrame, thr: float, n: int = 48) -> list[dict]:
    edges = np.linspace(0, len(idx), min(n, max(1, len(idx))) + 1).astype(int)
    out = []
    for i in range(len(edges) - 1):
        w = idx.iloc[edges[i]:edges[i + 1]]
        if not len(w):
            continue
        lab = "type" if "type" in w.columns else "pred_type"
        out.append({"start": int(edges[i]), "end": int(edges[i + 1]), "flows": int(len(w)),
                    "attacks": int((w["p_attack"] >= thr).sum()), "anomalies": int(w["anomaly_flag"].fillna(0).sum()),
                    "true_type": str(w[lab].astype(str).value_counts().index[0])})
    return out


def current_summary(c) -> dict:
    """What the dashboard shows: the user's latest scored file if any, else the reference scoring of the source file."""
    res = c.score_res
    if res is None:
        return reference_summary(c.S)
    thr = c.threshold
    hot = res.hot.to_dict(orient="records") if res.hot is not None else []
    return {"title": f"your file {res.file_name}", "short": res.file_name, "rows": res.total_rows, "scored": res.scored_rows,
            "failed": res.failed_rows, "counts": res.counts(thr), "risk": {k: int(v) for k, v in res.risk_distribution(thr).items()},
            "pred_types": {k: int(v) for k, v in res.type_distribution().items()},
            "windows": _windows_from_index(res.index, thr) if res.index is not None else [], "hot": hot,
            "seconds": round(res.seconds, 1), "chunks": res.n_chunks, "is_source": st.session_state.get("score_is_source", False),
            "ground_truth": res.ground_truth_metrics(thr, classes=c.mul_model.classes_) or None, "threshold": thr,
            "windows_by_true_type": res.y_type is not None}


def report_button(c, key: str, label: str = "PDF report", width="stretch"):
    def _build():
        return build_report(c.R, current_summary(c), c.alerts.frame(), c.threshold)
    st.download_button(label, data=_build, file_name="nids_security_report.pdf", mime="application/pdf",
                       icon=":material/picture_as_pdf:", key=key, width=width,
                       on_click=lambda: st.toast("Security report generated", icon=":material/picture_as_pdf:"))


_md_bold = re.compile(r"\*\*(.+?)\*\*")
_md_code = re.compile(r"`(.+?)`")


def md_html(t: str) -> str:
    return _md_bold.sub(r"<b>\1</b>", _md_code.sub(r"<code>\1</code>", html.escape(t)))


def flow_line(r: dict) -> str:
    port = r.get("dst_port")
    port = int(port) if port == port and port not in ("", None) else "?"
    sb, db = r.get("src_bytes", 0), r.get("dst_bytes", 0)
    sb = int(sb) if sb == sb else 0
    db = int(db) if db == db else 0
    true = f"   [true: {r['type']}]" if r.get("type") not in (None, "", float("nan")) and r.get("type") == r.get("type") else ""
    return (f'{str(r["pred_type"]):<10} p={r["p_attack"]:.3f}  {r.get("src_ip", "")} → {r.get("dst_ip", "")}  '
            f'{r.get("proto", "")}/{r.get("service", "")} {str(r.get("conn_state", "")):<4} :{port}  {sb}B↑ {db}B↓{true}')


# ----------------------------------------------------------------------------- explanation panel
def explain_panel(c, row: pd.DataFrame, key: str):
    """'Why was this flow flagged?' for one raw flow: binary P(attack) and predicted-type decomposition."""
    import plotly.graph_objects as go_
    from src.alerts import ACTIONS
    from src.explain import contributions, explain_text

    rb = contributions(c.bin_model, row, target_class=1)
    rm = contributions(c.mul_model, row)
    a, b = st.columns(2)
    for col, res, title in ((a, rb, "P(attack) — binary detector"), (b, rm, f"P({rm['class']}) — attack-type model")):
        t = res["table"].head(8).iloc[::-1]
        fig = go_.Figure(go_.Bar(x=t["contribution"], y=[f"{f} = {v if not isinstance(v, float) else round(v, 3)}" for f, v in
                                                         zip(t["feature"], t["value"])], orientation="h",
                                 marker_color=[ui.CRITICAL if v > 0 else ui.GOOD for v in t["contribution"]],
                                 hovertemplate="%{y}: %{x:+.3f}<extra></extra>"))
        ui.style(fig, 330, "contribution to the probability", None)
        fig.update_layout(title=f"{title}: {res['probability']:.3f} (base {res['bias']:.3f})", margin=dict(l=10, r=10, t=46, b=10))
        col.plotly_chart(fig, width="stretch", key=f"{key}_{title[:6]}")
    ui.note(f"<b>Why:</b> {md_html(explain_text(rm))}", "info")
    ui.note(f"<b>Recommended action ({rm['class']}):</b> {html.escape(ACTIONS.get(rm['class'], ''))}", "serious")
    st.caption("Decision-path decomposition of the deployed Random Forests: base rate + contributions = model probability "
               f"(check {rm['check']:.4f} = {rm['probability']:.4f}). Red pushes towards the class, green away. Association, not causation.")
