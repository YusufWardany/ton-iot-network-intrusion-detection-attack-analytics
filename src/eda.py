"""The 12 EDA figure groups of notebooks/01 (Fig 1 – Fig 12) rebuilt with Plotly for the dashboard.

Same definitions as the notebook: Fig 1 uses the raw source file, Fig 2–12 use the exactly de-duplicated
data with Zeek's original '-' values. Every interpretation number is computed from the data passed in.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

from src import ui

BLUE, ORANGE, AQUA, YELLOW, MAGENTA, GREEN, VIOLET = ui.BLUE, ui.ORANGE, ui.AQUA, ui.YELLOW, ui.MAGENTA, ui.GREEN, ui.VIOLET
SEQ = [BLUE, ORANGE, AQUA, YELLOW, MAGENTA, GREEN, VIOLET]


def _tc(t):
    return BLUE if t == "normal" else ORANGE


def style(fig, h=380, x=None, y=None, legend=None):
    return ui.style(fig, h, x, y, legend)


def type_order(df):
    return df["type"].value_counts().index.tolist()


# ----------------------------------------------------------------------------- figures
def fig1_placeholders(raw: pd.DataFrame):
    dash = (raw.astype(str) == "-").mean().mul(100).sort_values()
    dash = dash[dash > 0]
    nan_cells = int(raw.isna().sum().sum())
    fig = go.Figure(go.Bar(x=dash.values, y=dash.index, orientation="h", marker_color=BLUE,
                           text=[f"{v:.1f}%" for v in dash.values], textposition="outside",
                           hovertemplate="%{y}: %{x:.2f}% '-'<extra></extra>"))
    fig.update_xaxes(range=[0, 112])
    style(fig, 560, "% of rows with '-' (structural: field not applicable)", "column")
    fig.update_layout(title=f"Fig 1 · '-' placeholders per column — real NaN cells: {nan_cells}")
    facts = {"nan_cells": nan_cells, "service": dash.get("service", 0), "dns": dash.get("dns_AA", 0),
             "ssl": dash.get("ssl_version", 0), "http": dash.get("http_method", 0), "n_cols": int(len(dash))}
    return fig, facts


def fig2_targets(df):
    vc = df["label"].map({0: "normal", 1: "attack"}).value_counts()
    a = go.Figure(go.Bar(x=vc.index, y=vc.values, marker_color=[BLUE if k == "normal" else ORANGE for k in vc.index],
                         text=[f"{v:,} ({v / len(df):.1%})" for v in vc.values], textposition="outside",
                         hovertemplate="%{x}: %{y:,}<extra></extra>"))
    style(a, 380, "binary label", "connections").update_layout(title="Fig 2a · Normal vs attack")
    a.update_yaxes(range=[0, vc.max() * 1.18])
    tc = df["type"].value_counts()
    b = go.Figure(go.Bar(x=tc.index, y=tc.values, marker_color=[_tc(t) for t in tc.index], text=tc.values,
                         texttemplate="%{text:,}", textposition="outside", hovertemplate="%{x}: %{y:,}<extra></extra>"))
    style(b, 380, "type (blue = normal)", "connections").update_layout(title="Fig 2b · Records per attack type")
    facts = {"attack_pct": df["label"].mean() * 100, "largest": tc.index[0], "smallest": tc.index[-1],
             "smallest_n": int(tc.iloc[-1]), "ratio": tc.max() / tc.min()}
    return a, b, facts


def _stacked(ct, title, legend, colors):
    long = ct.reset_index().melt(id_vars="type", var_name=legend, value_name="pct")
    fig = px.bar(long, y="type", x="pct", color=legend, orientation="h", color_discrete_sequence=colors,
                 category_orders={"type": list(ct.index)})
    fig.update_traces(marker_line_color=ui.SURFACE, marker_line_width=1,
                      hovertemplate="%{y} · %{fullData.name}: %{x:.1f}%<extra></extra>")
    return style(fig, 430, "% of connections of the type", "", legend).update_layout(title=title)


def fig3_protocol(df, order):
    ct = pd.crosstab(df["type"], df["proto"], normalize="index").loc[order] * 100
    ct.index.name = "type"
    f = _stacked(ct, "Fig 3 · Protocol mix per type", "proto", [BLUE, ORANGE, AQUA])
    atk = ct.drop(index="normal")
    return f, {"normal_udp": ct.loc["normal"].get("udp", 0), "attacks_tcp_median": atk.get("tcp", pd.Series(0)).median()}


def fig4_service(df, order):
    s = df["service"].replace("-", "none")
    top = s.value_counts().index[:6]
    ct = pd.crosstab(df["type"], s.where(s.isin(top), "other"), normalize="index").loc[order] * 100
    ct = ct[[c for c in list(top) + ["other"] if c in ct.columns]]
    ct.index.name = "type"
    f = _stacked(ct, "Fig 4 · Application service per type", "service", SEQ)
    g = lambda t, c: ct.loc[t].get(c, 0)
    return f, {"normal_dns": g("normal", "dns"), "inj_http": g("injection", "http"), "pwd_http": g("password", "http"),
               "scan_none": g("scanning", "none")}


def fig5_conn_state(df, order):
    cs = pd.crosstab(df["type"], df["conn_state"], normalize="index").loc[order] * 100
    cs = cs[cs.max().sort_values(ascending=False).index[:9]]
    fig = px.imshow(cs.round(1), text_auto=".0f", color_continuous_scale=ui.SEQ_BLUE, aspect="auto",
                    labels=dict(x="conn_state (Zeek)", y="type", color="% of type"))
    style(fig, 440, "conn_state (Zeek)", "type").update_layout(title="Fig 5 · Connection state by type (% of rows)")
    g = lambda t, c: cs.loc[t].get(c, 0) if t in cs.index else 0
    return fig, {"backdoor_rej": g("backdoor", "REJ"), "dos_rej": g("dos", "REJ"), "scan_s0": g("scanning", "S0"),
                 "ransom_oth": g("ransomware", "OTH"), "inj_sf": g("injection", "SF"), "normal_s0": g("normal", "S0")}


def _box_stats(df, col, order, eps):
    v = np.log10(df[col].clip(lower=0) + eps)
    rows = []
    for t in order:
        s = v[df["type"] == t]
        q1, med, q3 = s.quantile([.25, .5, .75])
        iqr = q3 - q1
        rows.append(dict(t=t, q1=q1, med=med, q3=q3, lo=max(s.min(), q1 - 1.5 * iqr), hi=min(s.max(), q3 + 1.5 * iqr)))
    return rows


def fig6_7_box(df, col, order, figno):
    eps = 1e-6 if col == "duration" else 1
    fig = go.Figure()
    for r in _box_stats(df, col, order, eps):
        fig.add_trace(go.Box(y=[r["t"]], q1=[r["q1"]], median=[r["med"]], q3=[r["q3"]], lowerfence=[r["lo"]],
                             upperfence=[r["hi"]], orientation="h", name=r["t"], marker_color=_tc(r["t"]),
                             fillcolor=_tc(r["t"]), line=dict(color=ui.TEXT_2, width=1), showlegend=False))
    lab = f"log10({col} + {'1e-6' if col == 'duration' else '1'})"
    style(fig, 430, lab, "type").update_layout(title=f"Fig {figno} · {lab} by type (box = IQR, whiskers 1.5·IQR, no outliers)")
    fig.update_yaxes(categoryorder="array", categoryarray=order[::-1])
    med = df.groupby("type")[col].median()
    return fig, {"medians": med.to_dict()}


def fig8_scatter(df, n=15000, seed=42):
    s = df.sample(min(n, len(df)), random_state=seed)
    fig = go.Figure()
    for lab, c in [(0, BLUE), (1, ORANGE)]:
        m = s[s["label"] == lab]
        fig.add_trace(go.Scattergl(x=np.log10(m["src_ip_bytes"] + 1), y=np.log10(m["dst_ip_bytes"] + 1), mode="markers",
                                   name=["normal", "attack"][lab], marker=dict(color=c, size=5, opacity=0.35),
                                   hovertemplate="src %{x:.2f} · dst %{y:.2f}<extra>" + ["normal", "attack"][lab] + "</extra>"))
    style(fig, 470, "log10(src_ip_bytes + 1) — bytes sent by source", "log10(dst_ip_bytes + 1) — bytes sent back", "label")
    fig.update_layout(title=f"Fig 8 · Sent vs received bytes (reproducible {len(s):,}-flow sample, seed {seed})")
    zero = (df["dst_ip_bytes"] == 0).groupby(df["label"]).mean() * 100
    rep = df.groupby("label")["src_ip_bytes"].agg(lambda x: x.value_counts(normalize=True).iloc[0] * 100)
    return fig, {"zero_reply_normal": zero.get(0, 0), "zero_reply_attack": zero.get(1, 0), "top_value_share_attack": rep.get(1, 0)}


def fig9_ports(df, order):
    top = df["dst_port"].value_counts().index[:12]
    sub = df[df["dst_port"].isin(top)]
    pt = pd.crosstab(sub["type"], sub["dst_port"].astype(int)).reindex(order).fillna(0).astype(int)
    fig = px.imshow(np.log10(pt + 1), color_continuous_scale=ui.SEQ_BLUE, aspect="auto",
                    labels=dict(x="dst_port", y="type", color="log10(count+1)"))
    fig.update_traces(text=pt.values, texttemplate="%{text:,}", customdata=pt.values,
                      hovertemplate="%{y} → port %{x}: %{customdata:,} flows<extra></extra>")
    fig.update_xaxes(type="category")
    style(fig, 460, "destination port (top 12)", "type").update_layout(title="Fig 9 · Top-12 destination ports × type (cell = flows)")
    top_port = {t: int(df.loc[df["type"] == t, "dst_port"].value_counts().index[0]) for t in order}
    return fig, {"top_port": top_port, "ransom_445": int(pt.loc["ransomware"].get(445, 0)) if "ransomware" in pt.index else 0}


NUMS_CORR = ["duration", "src_bytes", "dst_bytes", "missed_bytes", "src_pkts", "src_ip_bytes", "dst_pkts", "dst_ip_bytes",
             "dns_qclass", "dns_qtype", "dns_rcode", "http_request_body_len", "http_response_body_len", "http_status_code", "label"]


def fig10_corr(df):
    corr = df[NUMS_CORR].corr(method="spearman")
    mask = np.triu(np.ones_like(corr, dtype=bool), k=1)
    z = corr.where(~mask)
    fig = go.Figure(go.Heatmap(z=z.values, x=corr.columns, y=corr.index, zmin=-1, zmax=1, colorscale=ui.DIVERGING,
                               text=np.where(mask, "", np.round(corr.values, 2).astype(str)), texttemplate="%{text}",
                               textfont=dict(size=9), colorbar=dict(title="Spearman ρ"),
                               hovertemplate="%{y} × %{x}: ρ = %{z:.3f}<extra></extra>"))
    style(fig, 600, "", "").update_layout(title="Fig 10 · Spearman correlation of numeric attributes (incl. label)")
    fig.update_yaxes(autorange="reversed")
    lab = corr["label"].drop("label").sort_values(key=abs, ascending=False)
    return fig, {"top": lab.head(4).round(3).to_dict(), "qclass_qtype": corr.loc["dns_qclass", "dns_qtype"],
                 "dpk_dipb": corr.loc["dst_pkts", "dst_ip_bytes"]}


def _pct_bar(series, order, title, ylab):
    v = series.loc[order]
    fig = go.Figure(go.Bar(x=order, y=v.values, marker_color=[_tc(t) for t in order], text=[f"{x:.0f}%" for x in v.values],
                           textposition="outside", hovertemplate="%{x}: %{y:.1f}%<extra></extra>"))
    fig.update_yaxes(range=[0, 112])
    return style(fig, 400, "type (blue = normal)", ylab).update_layout(title=title)


def fig11_zero_payload(df, order):
    z = ((df["src_bytes"] + df["dst_bytes"]) == 0).groupby(df["type"]).mean() * 100
    return _pct_bar(z, order, "Fig 11 · % of flows with zero payload bytes", "% of flows with src+dst bytes = 0"), z.round(1).to_dict()


def fig12_dns(df, order):
    d = (df["dns_qtype"] > 0).groupby(df["type"]).mean() * 100
    return _pct_bar(d, order, "Fig 12 · % of flows carrying a DNS query", "% of flows with dns_qtype > 0"), d.round(1).to_dict()


# ----------------------------------------------------------------------------- interpretations (numbers from data)
def interpretations(f) -> dict:
    """f: dict of facts returned by the figure functions. Returns {fig: (interpretation, security significance)}."""
    p5, p11, p12 = f["fig5"], f["fig11"], f["fig12"]
    return {
        "fig1": (f"There are **{f['fig1']['nan_cells']} real NaN cells**, but {f['fig1']['n_cols']} columns use Zeek's '-' "
                 f"placeholder: service {f['fig1']['service']:.1f}%, DNS flags {f['fig1']['dns']:.1f}%, SSL {f['fig1']['ssl']:.1f}%, "
                 f"HTTP {f['fig1']['http']:.1f}%. This is *structural* missingness (the protocol block does not exist), so it is "
                 "encoded as the category `none`, never imputed.",
                 "Imputing a DNS/SSL field that never existed would invent protocol activity and blur the normal-vs-attack signal."),
        "fig2": (f"{f['fig2']['attack_pct']:.1f}% of de-duplicated flows are attacks; the smallest class is "
                 f"**{f['fig2']['smallest']}** ({f['fig2']['smallest_n']:,} rows, imbalance {f['fig2']['ratio']:.0f}×).",
                 "Accuracy is misleading (always 'attack' ≈ 78%); we use precision, recall, false-alarm rate and macro-F1, and stratify the split."),
        "fig3": (f"Normal traffic is {f['fig3']['normal_udp']:.0f}% UDP, while the median attack type is "
                 f"{f['fig3']['attacks_tcp_median']:.0f}% TCP.",
                 "Transport protocol alone already separates much benign IoT chatter (DNS/mDNS over UDP) from TCP-based attacks."),
        "fig4": (f"Normal flows are {f['fig4']['normal_dns']:.0f}% DNS; injection is {f['fig4']['inj_http']:.0f}% HTTP and password "
                 f"{f['fig4']['pwd_http']:.0f}% HTTP; scanning has no application service in {f['fig4']['scan_none']:.0f}% of flows.",
                 "Web attacks (injection, xss, password) need payload inspection on HTTP services; probes never reach the application layer."),
        "fig5": (f"backdoor {p5['backdoor_rej']:.0f}% REJ, dos {p5['dos_rej']:.0f}% REJ, scanning {p5['scan_s0']:.0f}% S0, "
                 f"ransomware {p5['ransom_oth']:.0f}% OTH, injection {p5['inj_sf']:.0f}% SF. Normal is also "
                 f"{p5['normal_s0']:.0f}% S0 (one-way UDP DNS).",
                 "Connection state is a cheap real-time fingerprint: bursts of REJ/S0 from one host are classic probe/flood indicators."),
        "fig6": ("Most attacks are instantaneous: median duration " +
                 ", ".join(f"{t} {v:.3g}s" for t, v in list(f["fig6"]["medians"].items())[:10]) + ".",
                 "Short-lived flows cannot be judged by duration alone; rates and packet sizes are needed."),
        "fig7": ("Median source IP bytes: " + ", ".join(f"{t} {v:.0f}" for t, v in f["fig7"]["medians"].items()) + ".",
                 "Header-only probes (40–60 B) differ by orders of magnitude from data transfers → log scale and per-packet features."),
        "fig8": (f"{f['fig8']['zero_reply_attack']:.0f}% of attack flows and {f['fig8']['zero_reply_normal']:.0f}% of normal flows get "
                 f"no bytes back; attacks form stripes of identical byte counts (the most common attack size covers "
                 f"{f['fig8']['top_value_share_attack']:.0f}% of attack flows).",
                 "Repeated exact sizes are the signature of automated attack tools — and also why size-only fingerprints are easy to evade."),
        "fig9": ("Most frequent destination port per type: " + ", ".join(f"{t} → {p}" for t, p in f["fig9"]["top_port"].items()) +
                 f". Ransomware hits SMB 445 in {f['fig9']['ransom_445']:,} flows.",
                 "Ports reveal the attacked service: restrict SMB/RPC and unusual ports between IoT segments."),
        "fig10": ("Strongest monotonic correlations with the label: " + ", ".join(f"{k} ρ={v}" for k, v in f["fig10"]["top"].items()) +
                  f". Redundant pairs: dns_qclass–dns_qtype ρ={f['fig10']['qclass_qtype']:.2f}, dst_pkts–dst_ip_bytes "
                  f"ρ={f['fig10']['dpk_dipb']:.2f}.",
                  "DNS presence marks benign traffic; redundancy matters for linear models and motivated feature selection."),
        "fig11": ("Zero-payload share: " + ", ".join(f"{t} {v:.0f}%" for t, v in p11.items()) + ".",
                  "A rising share of zero-payload connections per device is an early warning of scanning/backdoor/ransomware activity."),
        "fig12": ("DNS-query share: " + ", ".join(f"{t} {v:.0f}%" for t, v in p12.items()) + ".",
                  "DNS activity is typical of benign devices; mitm abuses DNS, which explains its confusion with normal traffic."),
    }
