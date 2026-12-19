"""Data export: the three dataset exports (cleaned, engineered, AIE323 training package)."""
from __future__ import annotations

import pandas as pd
import streamlit as st

from src import data_prep as D
from src import features as F
from src import ui
from src.ctx import aie323_zip_path, load_prepared
from views.common import top_bar


def render(c):
    top_bar(c, "Data export", "Reproducible dataset exports built with the same cleaning and feature code as the deployed models")
    P = load_prepared()
    st.caption(f"Dataset version: `{D.SOURCE_NAME}` · sha256 `{P.source_sha256[:16]}` · generated with `src/data_prep.py`. "
               "Files are built only when you click.")
    e1, e2, e3 = st.columns(3)
    n_te = int(round(len(P.cleaned) * D.AIE323_SPLIT["test_size"]))
    with e1, st.container(border=True):
        st.markdown(f"#### A · Cleaned dataset\n{len(P.cleaned):,} rows × {P.cleaned.shape[1]} columns · duplicates removed, "
                    "'-' → `none` in categorical model fields, IPs/ports kept for audit, labels preserved, `row_id` = source row.")
        st.download_button("cleaned_network_dataset.csv", data=lambda: P.cleaned.to_csv(index=False).encode(),
                           file_name="cleaned_network_dataset.csv", mime="text/csv", width="stretch", key="dl_a", icon=":material/download:",
                           on_click=lambda: st.toast("Cleaned dataset downloaded", icon=":material/download:"))
    with e2, st.container(border=True):
        st.markdown(f"#### B · Engineered features\n{len(P.cleaned):,} rows · `row_id` + {len(F.MODEL_FEATURES)} pre-encoding features "
                    "(33 raw + 15 engineered, **not** scaled/encoded) + `label`, `type`.")
        st.download_button("engineered_network_features.csv", data=lambda: D.engineered_features(P.cleaned).to_csv(index=False).encode(),
                           file_name="engineered_network_features.csv", mime="text/csv", width="stretch", key="dl_b", icon=":material/download:",
                           on_click=lambda: st.toast("Engineered features downloaded", icon=":material/download:"))
    with e3, st.container(border=True):
        st.markdown(f"#### C · AIE323 training package\nZip: cleaned + engineered + train ({len(P.cleaned) - n_te:,}) / test ({n_te:,}) "
                    "of the notebook's 80/20 split, schema, dictionary, label map, quality report, duplicate audit, manifest, README.")
        st.download_button("aie323_training_export.zip",
                           data=lambda: open(aie323_zip_path(P.source_sha256, c.R["dataset"]["n_encoded_features"]), "rb"),
                           file_name="aie323_training_export.zip", mime="application/zip", width="stretch", key="dl_c",
                           icon=":material/folder_zip:", on_click=lambda: st.toast("Training package downloaded", icon=":material/download:"))
    ui.panel_title("Data dictionary preview", "📖", f"{len(P.cleaned.columns)} columns")
    dd = pd.DataFrame({"column": P.cleaned.columns, "dtype": [str(t) for t in P.cleaned.dtypes],
                       "used by models": ["yes" if col in F.REQUIRED_INPUT_COLS else ("target" if col in ("label", "type") else "no (audit only)")
                                          for col in P.cleaned.columns],
                       "example": [str(P.cleaned[col].iloc[0])[:40] for col in P.cleaned.columns]})
    st.dataframe(dd, width="stretch", hide_index=True, height=360)
    ui.note("<b>Graduation project hand-over:</b> the Phase-2 package is built offline with "
            "<code>python scripts/build_graduation_handover.py</code> (group-aware split, no near-duplicate overlap). "
            "It is a <b>candidate</b> until the nine processed network files are added.", "info")
