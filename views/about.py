"""About & limitations."""
from __future__ import annotations

import streamlit as st

from views.common import top_bar


def render(c):
    R = c.R
    top_bar(c, "About & limitations", "Method, versions and known limitations")
    d = R["dataset"]
    st.markdown(f"""
**Team (AIE323 Data Mining · Alamein International University).** Aseel Muhammed Elsayed (23101366) · Yehia Hassan Ahmed (22101071) ·
Aya Nasser Mohamed (24100509) · Sama Mohamed Mahmoud (23101394) · Youssif Yasser Said (22100809) · Sara Ashraf Ali (24100557).

**Data.** TON_IoT network dataset (UNSW Canberra) — {d['rows_raw']:,} Zeek connection records, {d['duplicates_removed']:,}
exact duplicates removed → {d['rows_clean']:,} flows; normal + 9 attack types.

**Pipeline (identical in training and here).** `src/features.py`: clean `'-'` placeholders → engineered flow features
(byte/packet ratios, rates, zero-payload flags, port class …) → `log1p` + standardisation for numerics, one-hot for
categoricals → model. IP addresses and source ports are **excluded** to avoid test-bed leakage.

**Models.** Binary: {R['binary']['best_model']}. Attack type: {R['multiclass']['best_model']}. Unsupervised:
Isolation Forest trained on normal traffic only (default threshold = **90th percentile** of normal training scores; adjustable in Settings).

**How the dashboard works.**
- *Risk level*: Critical = P(attack) ≥ 0.9 and anomalous · High = P ≥ 0.9 or (flagged and anomalous) · Medium = flagged or anomalous · Low = otherwise.
- *Threat level*: share of scored flows predicted as attacks (Low < 5% · Guarded < 20% · Elevated < 50% · High ≥ 50%).
- *Live replay*: real flows scored by the real models at a chosen speed; time is simulated because TON_IoT has no timestamps.
- *Explanations*: exact decision-path decomposition of the Random Forests (contributions add up to the model probability).

**Limitations.**
- Trained on one lab test-bed (TON_IoT); real enterprise traffic will differ → expect lower accuracy (concept/domain shift).
- *mitm* has only ~1,000 examples → its recall is the least reliable.
- Flow-level features only: no payload inspection, no time-window aggregation across flows.
- Probabilities are not calibrated against real-world attack base rates; a 0.9 score is not a 90% certainty in production.
- Predictions and explanations show statistical association, not causation; they are decision support for an analyst.
""")
    st.caption(f"Library versions used for training: {R.get('versions', {})}")
