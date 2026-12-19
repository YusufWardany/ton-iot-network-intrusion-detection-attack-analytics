"""Dark 'security operations centre' design system for the Streamlit app.

One place for colours, CSS, reusable HTML components (header bar, KPI cards, panels, status pills, console feed)
and the Plotly template, so every page looks the same.
Chart colours are the validated dark-mode steps of the categorical palette (colour-blind-safe adjacent pairs).
"""
from __future__ import annotations

import html

import plotly.graph_objects as go
import plotly.io as pio
import streamlit as st

# ----------------------------------------------------------------------------- palette
BG = "#0a1020"          # app background
SURFACE = "#111a2e"     # cards / panels
SURFACE_2 = "#17223a"   # raised elements, inputs
BORDER = "#22304d"
TEXT = "#e6edf7"
TEXT_2 = "#9fb0c8"
TEXT_3 = "#6b7d99"
ACCENT = "#338ced"

# categorical (dark steps): blue, orange, aqua, yellow, magenta, green, violet, red
BLUE, ORANGE, AQUA, YELLOW, MAGENTA, GREEN, VIOLET, RED = (
    "#338ced", "#e76624", "#00a888", "#d28e05", "#e24d8b", "#0aac23", "#9887ef", "#eb6263")
CATEGORICAL = [BLUE, ORANGE, AQUA, YELLOW, MAGENTA, GREEN, VIOLET, RED]
GREY = "#5b6b85"
# status (fixed, always shown with an icon/label)
GOOD, WARNING, SERIOUS, CRITICAL = "#0aac23", "#fbb315", "#f18a59", "#dc3c3d"
STATUS = {"good": GOOD, "warning": WARNING, "serious": SERIOUS, "critical": CRITICAL, "info": ACCENT, "neutral": TEXT_3}
# sequential single-hue blue ramp for heatmaps on a dark surface (dark = low, light = high)
SEQ_BLUE = [[0.0, "#0f1b33"], [0.25, "#16325f"], [0.5, "#1f5aa6"], [0.75, "#3d8fe6"], [1.0, "#a9d2ff"]]
# diverging (orange <- neutral -> blue)
DIVERGING = [[0.0, "#e76624"], [0.5, "#2a3550"], [1.0, "#338ced"]]


def type_color(t: str) -> str:
    return BLUE if t == "normal" else ORANGE


# ----------------------------------------------------------------------------- plotly template
def register_plotly_template():
    t = go.layout.Template()
    t.layout = go.Layout(
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)", colorway=CATEGORICAL,
        font=dict(family="Inter, Segoe UI, system-ui, sans-serif", color=TEXT_2, size=12),
        title=dict(font=dict(color=TEXT, size=14), x=0.01, xanchor="left"),
        xaxis=dict(gridcolor="rgba(120,140,170,0.10)", linecolor=BORDER, zerolinecolor=BORDER, tickcolor=BORDER,
                   title=dict(font=dict(color=TEXT_2))),
        yaxis=dict(gridcolor="rgba(120,140,170,0.12)", linecolor=BORDER, zerolinecolor=BORDER, tickcolor=BORDER,
                   title=dict(font=dict(color=TEXT_2))),
        legend=dict(bgcolor="rgba(0,0,0,0)", font=dict(color=TEXT_2), orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        hoverlabel=dict(bgcolor=SURFACE_2, bordercolor=BORDER, font=dict(color=TEXT)),
        coloraxis=dict(colorbar=dict(outlinewidth=0, tickfont=dict(color=TEXT_2), title=dict(font=dict(color=TEXT_2)))),
        margin=dict(l=10, r=10, t=56, b=10),
    )
    pio.templates["nid_dark"] = t
    pio.templates.default = "plotly_dark+nid_dark"


def style(fig, h=380, x=None, y=None, legend=None):
    """Common layout for every chart (dark, transparent, readable)."""
    fig.update_layout(height=h, template="plotly_dark+nid_dark", paper_bgcolor="rgba(0,0,0,0)",
                      plot_bgcolor="rgba(0,0,0,0)", legend_title_text=legend or "",
                      hoverlabel=dict(bgcolor=SURFACE_2, bordercolor=BORDER, font=dict(color=TEXT)))
    fig.update_xaxes(showgrid=False, linecolor=BORDER)
    fig.update_yaxes(gridcolor="rgba(120,140,170,0.12)", zeroline=False)
    if x is not None:
        fig.update_xaxes(title_text=x)
    if y is not None:
        fig.update_yaxes(title_text=y)
    return fig


# ----------------------------------------------------------------------------- CSS
CSS = f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=JetBrains+Mono:wght@400;500&display=swap');
@import url('https://fonts.googleapis.com/css2?family=Material+Symbols+Rounded:opsz,wght,FILL,GRAD@24,500,0,0&display=block');
.material-symbols-rounded {{ font-family:'Material Symbols Rounded'; font-weight:normal; font-style:normal; line-height:1; letter-spacing:normal; text-transform:none; white-space:nowrap; direction:ltr; -webkit-font-smoothing:antialiased; }}
html, body, [class*="css"], .stApp, .stMarkdown, button, input, textarea, select {{ font-family: 'Inter', 'Segoe UI', system-ui, sans-serif; }}
.stApp {{ background: radial-gradient(1200px 600px at 80% -10%, rgba(51,140,237,0.10), transparent 60%), {BG}; }}
[data-testid="stHeader"] {{ background: transparent; }}
.block-container {{ padding-top: 1.6rem; padding-bottom: 3rem; max-width: 1500px; }}
h1, h2, h3, h4 {{ color: {TEXT}; letter-spacing: -0.01em; }}
h2 {{ font-size: 1.15rem !important; font-weight: 600 !important; margin-top: 1.6rem !important; }}
h3 {{ font-size: 1.0rem !important; font-weight: 600 !important; }}
p, li, label, .stMarkdown {{ color: {TEXT_2}; }}
a {{ color: {ACCENT}; }}
code {{ color: #9cc8ff; background: rgba(51,140,237,0.10); border-radius: 4px; }}

/* sidebar */
[data-testid="stSidebar"] {{ background: linear-gradient(180deg, #0d1528 0%, #0a1020 100%); border-right: 1px solid {BORDER}; }}
[data-testid="stSidebar"] .stRadio label {{ padding: 6px 10px; border-radius: 8px; width: 100%; }}
[data-testid="stSidebar"] .stRadio label:hover {{ background: {SURFACE_2}; }}
[data-testid="stSidebar"] .stRadio [role="radiogroup"] > label:has(input:checked) {{ background: rgba(51,140,237,0.14); box-shadow: inset 3px 0 0 {ACCENT}; }}

/* native metrics become cards */
[data-testid="stMetric"] {{ background: {SURFACE}; border: 1px solid {BORDER}; border-radius: 12px; padding: 12px 14px 10px; }}
[data-testid="stMetricLabel"] p {{ text-transform: uppercase; letter-spacing: .06em; font-size: .68rem !important; color: {TEXT_3} !important; font-weight: 600; }}
[data-testid="stMetricValue"] {{ color: {TEXT}; font-weight: 700; font-size: 1.55rem !important; }}

/* tabs */
.stTabs [data-baseweb="tab-list"] {{ gap: 4px; border-bottom: 1px solid {BORDER}; flex-wrap: wrap; }}
.stTabs [data-baseweb="tab"] {{ background: transparent; border-radius: 8px 8px 0 0; padding: 8px 12px; color: {TEXT_2}; }}
.stTabs [aria-selected="true"] {{ background: {SURFACE}; color: {TEXT} !important; border: 1px solid {BORDER}; border-bottom: none; }}

/* containers */
[data-testid="stExpander"] {{ background: {SURFACE}; border: 1px solid {BORDER} !important; border-radius: 12px; }}
[data-testid="stForm"] {{ background: {SURFACE}; border: 1px solid {BORDER}; border-radius: 12px; }}
[data-testid="stPlotlyChart"] {{ background: {SURFACE}; border: 1px solid {BORDER}; border-radius: 12px; padding: 6px 8px; }}
[data-testid="stDataFrame"] {{ border: 1px solid {BORDER}; border-radius: 10px; }}
[data-testid="stFileUploaderDropzone"] {{ background: {SURFACE_2}; border: 1px dashed {BORDER}; }}
[data-testid="stChatMessage"] {{ background: {SURFACE}; border: 1px solid {BORDER}; border-radius: 12px; }}
.stAlert {{ border-radius: 10px; }}

/* buttons */
.stButton > button, .stDownloadButton > button, [data-testid="stFormSubmitButton"] > button {{
  border-radius: 9px; border: 1px solid {BORDER}; background: {SURFACE_2}; color: {TEXT}; font-weight: 500; transition: all .15s; }}
.stButton > button:hover, .stDownloadButton > button:hover {{ border-color: {ACCENT}; color: #fff; background: rgba(51,140,237,0.16); }}
button[kind="primary"], button[kind="primaryFormSubmit"] {{ background: linear-gradient(135deg, #2f7fd9, #338ced) !important; border: none !important; color: #fff !important; }}

/* ---- custom components ---- */
.nid-top {{ display:flex; align-items:center; justify-content:space-between; gap:16px; padding:12px 16px; margin-bottom:0;
  background: linear-gradient(135deg, rgba(51,140,237,0.12), rgba(17,26,46,0.9)); border:1px solid {BORDER}; border-radius:14px; }}
.nid-top .t {{ display:flex; align-items:center; gap:12px; }}
.nid-top .ic {{ width:42px; height:42px; border-radius:11px; display:flex; align-items:center; justify-content:center; font-size:22px;
  background: rgba(51,140,237,0.18); border:1px solid rgba(51,140,237,0.35); }}
.nid-top h1 {{ font-size:1.35rem !important; margin:0 !important; padding:0 !important; color:{TEXT}; font-weight:700; }}
.nid-top .sub {{ color:{TEXT_3}; font-size:.8rem; margin-top:2px; }}
.nid-pills {{ display:flex; flex-wrap:wrap; gap:6px; justify-content:flex-end; max-width:48%; }}
.nid-pill {{ display:inline-flex; align-items:center; gap:6px; padding:4px 10px; border-radius:999px; font-size:.72rem; font-weight:500;
  color:{TEXT_2}; background:{SURFACE_2}; border:1px solid {BORDER}; white-space:nowrap; }}
.nid-dot {{ width:7px; height:7px; border-radius:50%; display:inline-block; }}
.nid-dot.live {{ box-shadow:0 0 0 0 rgba(10,172,35,.6); animation:pulse 2s infinite; }}
@keyframes pulse {{ 0% {{box-shadow:0 0 0 0 rgba(10,172,35,.55);}} 70% {{box-shadow:0 0 0 7px rgba(10,172,35,0);}} 100% {{box-shadow:0 0 0 0 rgba(10,172,35,0);}} }}

.nid-grid {{ display:grid; gap:12px; margin: 4px 0 14px; }}
@media (max-width: 1100px) {{ .nid-grid {{ grid-template-columns:repeat(3,minmax(0,1fr)) !important; }} }}
@media (max-width: 640px)  {{ .nid-grid {{ grid-template-columns:repeat(2,minmax(0,1fr)) !important; }}
                              .nid-strip {{ flex-wrap:wrap; }} }}
.nid-kpi {{ background:{SURFACE}; border:1px solid {BORDER}; border-radius:12px; padding:13px 15px 11px; position:relative; overflow:hidden; }}
.nid-kpi::before {{ content:""; position:absolute; left:0; top:0; bottom:0; width:3px; background:var(--acc); opacity:.9; }}
.nid-kpi .l {{ text-transform:uppercase; letter-spacing:.07em; font-size:.66rem; color:{TEXT_3}; font-weight:600; }}
.nid-kpi .v {{ color:{TEXT}; font-size:1.6rem; font-weight:700; line-height:1.2; margin-top:4px; font-variant-numeric: tabular-nums; }}
.nid-kpi .v small {{ font-size:.8rem; color:{TEXT_3}; font-weight:500; margin-left:3px; }}
.nid-kpi .s {{ font-size:.72rem; margin-top:4px; color:var(--acc); font-weight:500; }}

.nid-panel-title {{ display:flex; align-items:center; justify-content:space-between; margin: 22px 0 8px; }}
.nid-panel-title .h {{ color:{TEXT}; font-weight:600; font-size:1.02rem; }}
.nid-panel-title .h span {{ color:{ACCENT}; margin-right:6px; }}
.nid-panel-title .m {{ color:{TEXT_3}; font-size:.75rem; font-family:'JetBrains Mono', monospace; }}

.nid-note {{ background:{SURFACE}; border:1px solid {BORDER}; border-left:3px solid var(--acc); border-radius:10px; padding:10px 13px;
  margin:6px 0 10px; color:{TEXT_2}; font-size:.88rem; }}
.nid-note b {{ color:{TEXT}; }}

.nid-console {{ background:#070c18; border:1px solid {BORDER}; border-radius:12px; padding:10px 12px; max-height:340px; overflow-y:auto;
  font-family:'JetBrains Mono', ui-monospace, monospace; font-size:.76rem; line-height:1.55; }}
.nid-console .row {{ white-space:pre-wrap; word-break:break-word; padding:2px 0; border-bottom:1px dashed rgba(34,48,77,.6); }}
.nid-console .ts {{ color:{TEXT_3}; }}
.nid-console .tag {{ font-weight:600; padding:0 6px; border-radius:4px; margin-right:6px; }}

.nid-sidebox {{ background:{SURFACE}; border:1px solid {BORDER}; border-radius:12px; padding:10px 12px; font-size:.78rem; color:{TEXT_2}; }}
.nid-sidebox .r {{ display:flex; justify-content:space-between; padding:3px 0; }}
.nid-sidebox .r b {{ color:{TEXT}; font-weight:600; font-variant-numeric: tabular-nums; }}
.nid-brand {{ display:flex; gap:10px; align-items:center; margin-bottom:6px; }}
.nid-brand .ic {{ font-size:24px; }}
.nid-brand .n {{ color:{TEXT}; font-weight:700; font-size:1.02rem; line-height:1.2; }}
.nid-brand .c {{ color:{TEXT_3}; font-size:.72rem; }}
.nid-risk {{ display:inline-block; padding:1px 8px; border-radius:999px; font-size:.7rem; font-weight:600; }}
.nid-strip {{ display:flex; flex-wrap:wrap; gap:6px 26px; align-items:center; background:{SURFACE}; border:1px solid {BORDER};
  border-radius:14px; padding:12px 18px; }}
.nid-strip-i .l {{ font-size:.64rem; letter-spacing:.08em; color:{TEXT_3}; font-weight:600; }}
.nid-strip-i .v {{ font-size:.95rem; font-weight:700; color:{TEXT}; margin-top:2px; white-space:nowrap; }}
.nid-strip-i .v small {{ color:{TEXT_3}; font-weight:500; font-size:.7rem; }}
.nid-mini {{ display:grid; grid-template-columns:70px 1fr 52px; align-items:center; gap:8px; font-size:.74rem; color:{TEXT_2}; margin:3px 0; }}
.nid-mini i {{ height:6px; background:{SURFACE_2}; border-radius:3px; overflow:hidden; display:block; }}
.nid-mini i b {{ display:block; height:6px; background:{ORANGE}; border-radius:3px; }}
.nid-mini em {{ font-style:normal; color:{TEXT}; text-align:right; font-variant-numeric:tabular-nums; }}
.nid-pred {{ background:#0d1528; border:1px solid {BORDER}; border-radius:12px; padding:12px 14px; margin:8px 0; }}
.nid-pred .l {{ font-size:.64rem; letter-spacing:.08em; color:{TEXT_3}; font-weight:600; }}
.nid-pred .v {{ font-size:1.6rem; font-weight:800; margin:2px 0; }}
.nid-pred .d {{ font-size:.82rem; color:{TEXT_2}; }}
.nid-answer {{ background:#0d1528; border:1px solid {BORDER}; border-radius:12px; padding:12px 14px; font-size:.86rem; color:{TEXT_2};
  line-height:1.55; margin:6px 0 8px; max-height:220px; overflow-y:auto; }}
.nid-answer b {{ color:{TEXT}; }}
.nid-answer .ev {{ margin-top:8px; font-size:.72rem; color:{TEXT_3}; font-family:'JetBrains Mono', monospace; }}
[data-testid="stVerticalBlockBorderWrapper"] {{ background:{SURFACE}; border-color:{BORDER} !important; border-radius:14px !important; }}
</style>
"""


def inject_css():
    st.markdown(CSS, unsafe_allow_html=True)


def _e(x) -> str:
    return html.escape(str(x))


# ----------------------------------------------------------------------------- components
def pill(text: str, status: str = "neutral", live: bool = False) -> str:
    c = STATUS.get(status, status)
    return (f'<span class="nid-pill"><span class="nid-dot{" live" if live else ""}" style="background:{c}"></span>'
            f'{_e(text)}</span>')


def header(icon: str, title: str, subtitle: str, pills: list[str] | None = None, icon_html: str | None = None):
    ic = icon_html if icon_html is not None else _e(icon)
    st.markdown(f'<div class="nid-top"><div class="t"><div class="ic">{ic}</div><div><h1>{_e(title)}</h1>'
                f'<div class="sub">{_e(subtitle)}</div></div></div><div class="nid-pills">{"".join(pills or [])}</div></div>',
                unsafe_allow_html=True)


def kpi(label: str, value, unit: str | None = None, sub: str | None = None, status: str = "info") -> str:
    c = STATUS.get(status, status)
    u = f"<small>{_e(unit)}</small>" if unit else ""
    s = f'<div class="s">{_e(sub)}</div>' if sub else ""
    return f'<div class="nid-kpi" style="--acc:{c}"><div class="l">{_e(label)}</div><div class="v">{_e(value)}{u}</div>{s}</div>'


def kpi_row(cards: list[str], cols: int | None = None):
    n = cols or len(cards)
    st.markdown(f'<div class="nid-grid" style="grid-template-columns:repeat({n},minmax(0,1fr))">{"".join(cards)}</div>',
                unsafe_allow_html=True)


def panel_title(title: str, icon: str = "▍", meta: str = ""):
    st.markdown(f'<div class="nid-panel-title"><div class="h"><span>{icon}</span>{_e(title)}</div>'
                f'<div class="m">{_e(meta)}</div></div>', unsafe_allow_html=True)


def note(text_html: str, status: str = "info"):
    st.markdown(f'<div class="nid-note" style="--acc:{STATUS.get(status, status)}">{text_html}</div>', unsafe_allow_html=True)


def risk_level(p_attack: float, anomaly: float | int) -> str:
    """Analyst triage label from the two model outputs (no new model)."""
    if p_attack != p_attack:   # NaN
        return "Unscored"
    if p_attack >= 0.9:
        return "Critical" if anomaly else "High"
    if p_attack >= 0.5:
        return "High" if anomaly else "Medium"
    return "Medium" if anomaly else "Low"


RISK_COLORS = {"Critical": CRITICAL, "High": SERIOUS, "Medium": WARNING, "Low": GOOD, "Unscored": GREY}


def console(rows: list[dict]):
    """rows: {ts, tag, color, text} → monospace detection feed."""
    out = []
    for r in rows:
        out.append(f'<div class="row"><span class="ts">{_e(r.get("ts", ""))}</span> '
                   f'<span class="tag" style="color:{r["color"]};background:{r["color"]}22">{_e(r["tag"])}</span>'
                   f'<span style="color:{TEXT_2}">{_e(r["text"])}</span></div>')
    st.markdown(f'<div class="nid-console">{"".join(out)}</div>', unsafe_allow_html=True)


def insight_cards(items: list[tuple[str, str]]):
    """(text, evidence) pairs → 2-column grid of numbered insight cards."""
    cards = "".join(
        f'<div class="nid-kpi" style="--acc:{CATEGORICAL[i % len(CATEGORICAL)]}"><div class="l">Insight {i + 1} · {_e(ev)}</div>'
        f'<div style="color:{TEXT};font-size:.9rem;margin-top:6px;line-height:1.45">{_e(t).replace("-&gt;", "→")}</div></div>'
        for i, (t, ev) in enumerate(items))
    st.markdown(f'<div class="nid-grid" style="grid-template-columns:repeat(2,minmax(0,1fr))">{cards}</div>', unsafe_allow_html=True)


def sidebar_brand():
    st.sidebar.markdown('<div class="nid-brand"><div class="ic">🛡️</div><div><div class="n">IoT Intrusion Detection</div>'
                        '<div class="c">AIE323 · Data Mining · Project 4</div></div></div>', unsafe_allow_html=True)


def sidebar_status(rows: list[tuple[str, str]]):
    body = "".join(f'<div class="r"><span>{_e(k)}</span><b>{v}</b></div>' for k, v in rows)
    st.sidebar.markdown(f'<div class="nid-sidebox">{body}</div>', unsafe_allow_html=True)
