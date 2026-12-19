"""Attack-type classifier: multiclass results, per-class recall, confusion matrix, imbalance."""
from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st

from src import ui
from views.common import top_bar


def render(c):
    R, o = c.R, c.type_order
    top_bar(c, "Attack-type classifier", "Which of the 10 classes (normal + 9 attacks) a flow belongs to · held-out test set")
    pc = pd.DataFrame(R["multiclass"]["deployed_per_class"]).T.loc[o]
    acc = float((c.tp["pred_type"] == c.tp["type"]).mean())
    worst = pc["recall"].idxmin()
    ui.kpi_row([
        ui.kpi("Macro-F1 (deployed)", f"{R['multiclass']['deployed_macro_f1']:.4f}", sub="all 10 classes weighted equally", status="good"),
        ui.kpi("Accuracy", f"{acc:.4f}", sub=f"{len(c.tp):,} test flows", status="info"),
        ui.kpi("Weakest class", worst, sub=f"recall {pc.loc[worst, 'recall']:.3f}", status="serious"),
        ui.kpi("Best model (notebook)", R["multiclass"]["best_model"], sub="see table", status="neutral")])
    t1, t2, t3 = st.tabs(["Per-class results", "Confusion matrix", "Model comparison & imbalance"])
    with t1:
        a, b = st.columns([1, 1.1])
        fig = px.bar(pc.reset_index(), x="recall", y="index", orientation="h", title="Per-class recall (deployed model)",
                     range_x=[min(0.5, pc["recall"].min() - .05), 1.0], labels={"index": ""}, text="recall")
        fig.update_traces(texttemplate="%{text:.3f}", textposition="inside", insidetextanchor="end", textfont=dict(color="#ffffff"),
                          marker_color=[ui.SERIOUS if r < 0.9 else ui.BLUE for r in pc["recall"]])
        a.plotly_chart(ui.style(fig, 440), width="stretch")
        b.dataframe(pc.style.format(precision=4), width="stretch", height=440)
        ui.note(f"<b>{worst}</b> has the lowest recall: it has the fewest training examples and its flows look like other "
                "types (see the confusion matrix). Orange bars are classes with recall below 0.90.", "warning")
    with t2:
        cm = np.array(R["multiclass"]["confusion_matrix"])
        norm = st.toggle("Show % of the actual class (off = counts)", value=True)
        z = (cm / cm.sum(axis=1, keepdims=True) * 100).round(1) if norm else cm
        fig = px.imshow(z, x=o, y=o, color_continuous_scale=ui.SEQ_BLUE, text_auto=".0f" if norm else ",d",
                        labels=dict(x="Predicted", y="Actual", color="% of row" if norm else "flows"), title="Confusion matrix")
        fig.update_traces(customdata=cm, hovertemplate="actual %{y} → predicted %{x}: %{customdata:,} flows<extra></extra>")
        st.plotly_chart(ui.style(fig, 520), width="stretch")
        st.markdown("**Most frequent confusions**")
        st.dataframe(pd.DataFrame(R["multiclass"]["top_confusions"]), width="stretch", hide_index=True)
    with t3:
        mres = pd.DataFrame(R["multiclass"]["test"]).set_index("model")
        st.dataframe(mres.sort_values("macro_f1", ascending=False).style.format(precision=4), width="stretch")
        st.caption("Imbalance handling variants (e.g. class weights) are rows of this table; all models use the same pipeline and split.")
        if c.V:
            vm = c.V["multiclass"]
            st.markdown(f"**Versions:** notebook candidate **{vm['candidate_notebook']['name']}** macro-F1 "
                        f"{vm['candidate_notebook']['macro_f1']:.4f} · deployed **{vm['deployed_app']['config']}** macro-F1 "
                        f"{vm['deployed_app']['macro_f1']:.4f}")
