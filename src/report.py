"""One-click PDF security report (Export report button). Pure reportlab, no browser needed.

Content comes only from: project_results.json (test metrics), the scoring summary on screen
(the user's upload, or the reference scoring of the source file), the alert store and the saved insights.
"""
from __future__ import annotations

import datetime as dt
import io

from reportlab.graphics.charts.barcharts import HorizontalBarChart
from reportlab.graphics.shapes import Drawing, String
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import cm
from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

BLUE = colors.HexColor("#1b64be")
ss = getSampleStyleSheet()
H1 = ParagraphStyle("h1", parent=ss["Heading1"], fontSize=17, textColor=BLUE, spaceAfter=4)
H2 = ParagraphStyle("h2", parent=ss["Heading2"], fontSize=12.5, spaceBefore=10, spaceAfter=4)
B = ParagraphStyle("b", parent=ss["BodyText"], fontSize=9.5, leading=13)
SM = ParagraphStyle("sm", parent=B, fontSize=8.2, leading=10.5, textColor=colors.HexColor("#555555"))
RISK_COL = {"Critical": "#dc3c3d", "High": "#f18a59", "Medium": "#d28e05", "Low": "#0aac23"}


def _table(rows, widths, header=True, font=8.6):
    t = Table([[Paragraph(str(c), ParagraphStyle("t", parent=B, fontSize=font, leading=font + 2.5)) for c in r] for r in rows],
              colWidths=widths, repeatRows=1 if header else 0)
    st = [("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#cfd6df")), ("VALIGN", (0, 0), (-1, -1), "TOP"),
          ("TOPPADDING", (0, 0), (-1, -1), 2.5), ("BOTTOMPADDING", (0, 0), (-1, -1), 2.5)]
    if header:
        st.append(("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#e8f1fc")))
    t.setStyle(TableStyle(st))
    return t


def _bars(data: dict, title: str, width=16 * cm, height=6 * cm, color="#e76624"):
    d = Drawing(width, height)
    ch = HorizontalBarChart()
    ch.x, ch.y, ch.width, ch.height = 2.6 * cm, 0.4 * cm, width - 4.2 * cm, height - 1.3 * cm
    items = list(data.items())[::-1]
    ch.data = [[v for _, v in items]]
    ch.categoryAxis.categoryNames = [k for k, _ in items]
    ch.categoryAxis.labels.fontSize = 7.5
    ch.valueAxis.labels.fontSize = 7
    ch.valueAxis.valueMin = 0
    ch.bars[0].fillColor = colors.HexColor(color)
    ch.bars[0].strokeColor = None
    for i, (k, _) in enumerate(items):
        if k == "normal":
            ch.bars[(0, i)].fillColor = colors.HexColor("#338ced")
    ch.categoryAxis.labels.fontName = ch.valueAxis.labels.fontName = "Helvetica"
    d.add(ch)
    d.add(String(0, height - 0.45 * cm, title, fontSize=9, fontName="Helvetica-Bold", fillColor=colors.HexColor("#333333")))
    return d


def reference_summary(S: dict) -> dict:
    """Dashboard/report summary of the precomputed reference scoring (artifacts/dashboard_summary.json)."""
    return {"title": f"reference scoring of {S['source']}", "short": "Reference: source file", "rows": S["rows"],
            "scored": S["scored"], "failed": S["failed"], "counts": S["counts"], "risk": S["risk"],
            "pred_types": S["pred_types"], "windows": S["windows"], "hot": S["hot"], "seconds": S["seconds"],
            "chunks": S["chunks"], "is_source": True, "ground_truth": None, "threshold": S["threshold"],
            "windows_by_true_type": True}


def build_report(results: dict, scoring: dict, alerts_df=None, threshold: float = 0.5) -> bytes:
    """scoring: {title, rows, scored, failed, counts{attack,normal,anomalies}, risk{...}, pred_types{...},
    ground_truth (optional dict), hot (list of dicts)}"""
    buf = io.BytesIO()
    doc = SimpleDocTemplate(buf, pagesize=A4, leftMargin=1.7 * cm, rightMargin=1.7 * cm, topMargin=1.5 * cm, bottomMargin=1.5 * cm,
                            title="NIDS security report")
    W = A4[0] - 3.4 * cm
    d, bm = results["dataset"], results["binary"]["deployed_test_metrics"]
    story = [Paragraph("NIDS · IoT Network Intrusion Detection — security report", H1),
             Paragraph(f"Generated {dt.datetime.now():%Y-%m-%d %H:%M} · decision threshold {threshold:.2f} · "
                       f"models: Random Forest (binary + attack type) and Isolation Forest", SM), Spacer(1, 6)]
    n = max(1, scoring["scored"])
    c = scoring["counts"]
    story += [Paragraph(f"1. Traffic scored — {scoring['title']}", H2),
              _table([["Input rows", "Scored", "Failed", "Predicted attack", "Predicted normal", "Anomalies"],
                      [f"{scoring['rows']:,}", f"{scoring['scored']:,}", f"{scoring.get('failed', 0):,}",
                       f"{c['attack']:,} ({c['attack'] / n:.1%})", f"{c['normal']:,} ({c['normal'] / n:.1%})",
                       f"{c['anomalies']:,} ({c['anomalies'] / n:.1%})"]], [W / 6] * 6)]
    risk = scoring.get("risk") or {}
    if risk:
        story += [Spacer(1, 6), _table([["Risk level", "Flows", "Share", "Rule"]] + [
            [f'<font color="{RISK_COL[k]}"><b>{k}</b></font>', f"{v:,}", f"{v / n:.1%}",
             {"Critical": "P(attack) ≥ 0.9 and anomalous", "High": "P ≥ 0.9, or flagged and anomalous",
              "Medium": "flagged, or anomalous only", "Low": "neither"}[k]] for k, v in risk.items()],
            [W * .16, W * .16, W * .14, W * .54])]
    if scoring.get("ground_truth"):
        g = scoring["ground_truth"]
        txt = []
        if "binary" in g:
            b = g["binary"]
            txt.append(f"precision {b['precision']:.4f}, recall {b['recall']:.4f}, false alarms {b['FP']:,} ({b['false_alarm_rate']:.2%}), "
                       f"missed attacks {b['FN']:,}")
        if "multiclass" in g:
            txt.append(f"attack-type accuracy {g['multiclass']['accuracy']:.4f}, macro-F1 {g['multiclass']['macro_f1']:.4f}")
        story += [Spacer(1, 4), Paragraph("<b>Against the labels in this file:</b> " + "; ".join(txt) + "."
                                          + (" <i>The file contains rows used for training, so these are not test metrics.</i>"
                                             if scoring.get("is_source") else ""), B)]
    if scoring.get("pred_types"):
        story += [Spacer(1, 6), _bars(scoring["pred_types"], "Predicted attack type (flows)")]
    hot = scoring.get("hot") or []
    if hot:
        story += [Paragraph("2. Highest-risk flows", H2), _table(
            [["Row", "Source → destination", "Proto/service", "State", "Port", "P(attack)", "Risk", "Predicted", "True"]] + [
                [f"{int(h['row_number']):,}", f"{h.get('src_ip', '')} → {h.get('dst_ip', '')}", f"{h.get('proto', '')}/{h.get('service', '')}",
                 h.get("conn_state", ""), h.get("dst_port", ""), f"{h['p_attack']:.3f}",
                 f'<font color="{RISK_COL.get(h["risk_level"], "#333")}">{h["risk_level"]}</font>', h["pred_type"], h.get("type", "") or "—"]
                for h in hot[:14]], [W * x for x in (.08, .24, .12, .07, .07, .09, .09, .12, .12)], font=7.6)]
    if alerts_df is not None and len(alerts_df):
        a = alerts_df
        story += [Paragraph("3. Alert center", H2),
                  Paragraph(f"{len(a):,} alerts in this session, {int((~a['acknowledged']).sum()):,} not yet acknowledged. "
                            f"By predicted type: " + ", ".join(f"{k} {v}" for k, v in a["pred_type"].value_counts().items()) + ".", B)]
    story += [Paragraph("4. Model quality (held-out test set, 38,095 flows)", H2),
              _table([["Task", "Model", "Result"],
                      ["Normal vs attack", "Random Forest (deployed)", f"F1 {bm['f1']:.4f} · precision {bm['precision']:.4f} · recall {bm['recall']:.4f} · "
                                                                        f"false alarms {bm['false_alarm_rate']:.2%}"],
                      ["Attack type (10 classes)", "Random Forest (deployed)",
                       f"macro-F1 {results['multiclass']['deployed_macro_f1']:.4f} · accuracy {results['multiclass']['deployed_accuracy']:.4f}"],
                      ["Unsupervised", "Isolation Forest (normal-only)", f"ROC-AUC {results['isolation_forest']['metrics']['roc_auc']:.3f}"]],
                     [W * .22, W * .28, W * .5]),
              Paragraph("5. Key insights", H2)]
    story += [Paragraph(f"• {i.replace('->', '→')}", B) for i in results.get("insights", [])]
    story += [Paragraph("6. Limitations", H2), Paragraph(
        f"Trained on one simulated IoT test-bed (TON_IoT, {d['rows_raw']:,} flows); flow-level features only; the mitm class is small "
        "(1,041 flows); probabilities are not calibrated to real-world attack rates. Predictions are decision support for an analyst, "
        "not proof of an attack.", B)]
    doc.build(story)
    return buf.getvalue()
