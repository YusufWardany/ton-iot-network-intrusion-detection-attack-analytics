"""Shared data-engineering layer for the TON_IoT network data.

ONE implementation, used by:
  * the Streamlit app (Overview & EDA page, dataset export buttons),
  * the AIE323 training export package (aie323_training_export.zip),
  * the Graduation Phase-2 handover (scripts/build_graduation_handover.py).

Model-specific preprocessing (cleaning of '-', engineered features, encoding) lives in src/features.py
and is only *called* from here, so there is no second preprocessing pipeline.
"""
from __future__ import annotations

import hashlib
import io
import json
import zipfile
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from src import features as F

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SOURCE = ROOT / "data" / "train_test_network.csv.gz"
SOURCE_NAME = "TON_IoT network — train_test_network.csv"
AIE323_SPLIT = {"test_size": 0.20, "stratify": "type", "random_state": 42}

LABEL_COLS = [F.TARGET_BINARY, F.TARGET_MULTI]
TYPE_ORDER_DEFAULT = ["normal", "scanning", "ddos", "injection", "password", "dos", "backdoor", "xss", "ransomware", "mitm"]
ATTACK_DESCRIPTIONS = {
    "normal": "Benign background traffic of the IoT/IIoT test-bed.",
    "scanning": "Probing hosts/ports to discover open services.",
    "dos": "Denial of service: flooding a service from one source.",
    "ddos": "Distributed denial of service: flooding from many sources.",
    "injection": "Injecting code/SQL into web requests.",
    "xss": "Cross-site scripting: malicious script in web content.",
    "password": "Password / brute-force credential attacks.",
    "backdoor": "Remote-access backdoor channel.",
    "ransomware": "Ransomware spreading / encrypting files (SMB, RPC).",
    "mitm": "Man-in-the-middle (ARP/DNS spoofing).",
}


# ----------------------------------------------------------------------------- loading
def sha256_file(path: Path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(chunk), b""):
            h.update(b)
    return h.hexdigest()


def load_raw(path: Path | str = DEFAULT_SOURCE) -> pd.DataFrame:
    df = pd.read_csv(path, low_memory=True)
    df.columns = [str(c).replace("\ufeff", "").strip() for c in df.columns]
    return df


def validate_source_schema(raw: pd.DataFrame) -> list[str]:
    """Return a list of problems (empty list = schema OK)."""
    need = F.REQUIRED_INPUT_COLS + F.IDENTIFIER_COLS + ["dst_ip"] + LABEL_COLS
    missing = sorted(set(need) - set(raw.columns))
    probs = [f"missing column: {c}" for c in missing]
    if not probs:
        if not set(raw[F.TARGET_BINARY].unique()) <= {0, 1}:
            probs.append("label contains values other than 0/1")
        bad = ((raw[F.TARGET_BINARY] == 0) != (raw[F.TARGET_MULTI] == "normal")).sum()
        if bad:
            probs.append(f"{bad} rows where label and type disagree")
    return probs


# ----------------------------------------------------------------------------- cleaning (documented policy)
def deduplicate(raw: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Remove exact duplicates while preserving original source row IDs."""

    row_ids = np.arange(len(raw), dtype=np.int64)

    # Hash the original data directly; do not copy all 44 columns.
    hashes = pd.util.hash_pandas_object(raw, index=False)
    first = ~hashes.duplicated(keep="first")

    # Keep only the small metadata needed to build the duplicate audit.
    meta = pd.DataFrame({
        "_h": hashes.to_numpy(copy=False),
        "row_id": row_ids,
        "label": raw[F.TARGET_BINARY].to_numpy(copy=False),
        "type": raw[F.TARGET_MULTI].to_numpy(copy=False),
    })

    grp = meta.groupby("_h", sort=False)

    audit = pd.DataFrame({
        "first_row_id": grp["row_id"].first(),
        "copies_in_source": grp.size(),
        "label": grp["label"].first(),
        "type": grp["type"].first(),
    })

    audit = audit[audit["copies_in_source"] > 1].reset_index(drop=True)
    audit["removed_copies"] = audit["copies_in_source"] - 1
    audit = audit.sort_values(
        ["removed_copies", "first_row_id"],
        ascending=[False, True]
    ).reset_index(drop=True)

    # Make only one copy: the rows that remain after deduplication.
    keep = first.to_numpy()
    out = raw.loc[first].copy().reset_index(drop=True)
    out.insert(0, "row_id", row_ids[keep])

    return out, audit


def clean_dataset(raw: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Clean the deduplicated dataset while preserving audit information."""

    dedup, audit = deduplicate(raw)

    cleaned = F.clean_raw(dedup, copy=False)

    for c in F.TEXT_COLS:
        if c in cleaned.columns:
            cleaned[c] = cleaned[c].astype(str).replace({"-": ""})

    return cleaned, audit


def engineered_features(cleaned: pd.DataFrame) -> pd.DataFrame:
    """Export B: the 48 PRE-encoding model features (33 raw inputs + 15 engineered), built with the same
    FlowFeatureBuilder that sits inside the deployed pipelines, plus row_id and the two labels."""
    feats = F.FlowFeatureBuilder().transform(cleaned)
    out = pd.concat([cleaned[["row_id"]].reset_index(drop=True), feats.reset_index(drop=True),
                     cleaned[LABEL_COLS].reset_index(drop=True)], axis=1)
    return out


def model_input_hash(cleaned: pd.DataFrame) -> pd.Series:
    """Hash of the 33 raw model-input fields: rows with equal hash are identical *for the model*."""
    return pd.util.hash_pandas_object(cleaned[F.REQUIRED_INPUT_COLS], index=False).astype("uint64")


# ----------------------------------------------------------------------------- audits
def quality_audit(raw: pd.DataFrame, cleaned: pd.DataFrame, dup_audit: pd.DataFrame) -> dict:
    dash = (raw.astype(str) == "-").mean().mul(100).round(2)
    feat_cols = [c for c in raw.columns if c not in LABEL_COLS]
    conflicts_exact = int((raw.groupby(feat_cols, dropna=False)[F.TARGET_MULTI].nunique() > 1).sum())
    h = model_input_hash(cleaned)
    g = pd.DataFrame({"h": h.values, "t": cleaned[F.TARGET_MULTI].values}).groupby("h")["t"].nunique()
    conflict_groups = g[g > 1].index
    out_rows = []
    for c in ["duration", "src_bytes", "dst_bytes", "src_pkts", "dst_pkts", "src_ip_bytes", "dst_ip_bytes", "missed_bytes"]:
        s = cleaned[c]
        q1, q3 = s.quantile([.25, .75])
        hi = q3 + 1.5 * (q3 - q1)
        o = s > hi
        out_rows.append({"feature": c, "median": float(s.median()), "p99": float(s.quantile(.99)), "max": float(s.max()),
                         "skew": round(float(s.skew()), 2), "pct_iqr_outliers": round(float(o.mean() * 100), 2),
                         "pct_attacks_among_outliers": round(float(cleaned.loc[o, F.TARGET_BINARY].mean() * 100), 2) if o.any() else None})
    tc = cleaned[F.TARGET_MULTI].value_counts()
    return {
        "source_rows": int(len(raw)), "source_columns": int(raw.shape[1]),
        "real_nan_cells": int(raw.isna().sum().sum()),
        "dash_placeholder_pct": {k: float(v) for k, v in dash[dash > 0].sort_values(ascending=False).items()},
        "exact_duplicate_rows_removed": int(len(raw) - len(cleaned)),
        "exact_duplicate_groups": int(len(dup_audit)),
        "cleaned_rows": int(len(cleaned)),
        "exact_conflicting_label_groups": conflicts_exact,
        "model_input_duplicate_rows": int(h.duplicated().sum()),
        "model_input_unique_vectors": int(h.nunique()),
        "model_input_conflicting_groups": int(len(conflict_groups)),
        "model_input_conflicting_rows": int(h.isin(conflict_groups).sum()),
        "outliers": out_rows,
        "class_counts": {k: int(v) for k, v in tc.items()},
        "attack_share_pct": round(float(cleaned[F.TARGET_BINARY].mean() * 100), 2),
        "imbalance_ratio_max_min": round(float(tc.max() / tc.min()), 1),
    }


# ----------------------------------------------------------------------------- schema / dictionary
FIELD_DOCS = {
    "row_id": "0-based row number in the source CSV (provenance; not a feature)",
    "src_ip": "source IP (identifier; EXCLUDED from model inputs - test-bed leakage)",
    "src_port": "source port (ephemeral; EXCLUDED from model inputs)",
    "dst_ip": "destination IP (identifier; EXCLUDED from model inputs)",
    "dst_port": "destination port (attacked service)", "proto": "transport protocol (tcp/udp/icmp)",
    "service": "application protocol detected by Zeek ('none' = not detected)",
    "duration": "connection duration in seconds", "src_bytes": "payload bytes sent by source",
    "dst_bytes": "payload bytes sent by destination", "conn_state": "Zeek connection state (S0, SF, REJ, OTH, ...)",
    "missed_bytes": "bytes missed by the sensor", "src_pkts": "packets sent by source", "src_ip_bytes": "IP-level bytes sent by source",
    "dst_pkts": "packets sent by destination", "dst_ip_bytes": "IP-level bytes sent by destination",
    "dns_query": "DNS query name (free text; EXCLUDED)", "dns_qclass": "DNS query class code", "dns_qtype": "DNS query type code",
    "dns_rcode": "DNS response code", "dns_AA": "DNS authoritative-answer flag", "dns_RD": "DNS recursion-desired flag",
    "dns_RA": "DNS recursion-available flag", "dns_rejected": "DNS query rejected flag", "ssl_version": "SSL/TLS version",
    "ssl_cipher": "SSL/TLS cipher", "ssl_resumed": "SSL session resumed flag", "ssl_established": "SSL session established flag",
    "ssl_subject": "certificate subject (free text; EXCLUDED)", "ssl_issuer": "certificate issuer (free text; EXCLUDED)",
    "http_trans_depth": "HTTP pipelining depth", "http_method": "HTTP method", "http_uri": "HTTP URI (free text; EXCLUDED)",
    "http_version": "HTTP version", "http_request_body_len": "HTTP request body length", "http_response_body_len": "HTTP response body length",
    "http_status_code": "HTTP status code", "http_user_agent": "HTTP user agent (free text; EXCLUDED)",
    "http_orig_mime_types": "MIME types sent by client", "http_resp_mime_types": "MIME types sent by server",
    "weird_name": "Zeek 'weird' event name", "weird_addl": "Zeek weird additional info (free text; EXCLUDED)",
    "weird_notice": "Zeek weird notice flag",
    "total_bytes": "src_bytes + dst_bytes", "total_pkts": "src_pkts + dst_pkts", "bytes_ratio": "src_bytes / (dst_bytes + 1)",
    "pkts_ratio": "src_pkts / (dst_pkts + 1)", "src_bytes_per_pkt": "src_ip_bytes / (src_pkts + 1)",
    "dst_bytes_per_pkt": "dst_ip_bytes / (dst_pkts + 1)", "src_header_overhead": "max(src_ip_bytes - src_bytes, 0)",
    "bytes_per_sec": "total_bytes / (duration + 0.001)", "pkts_per_sec": "total_pkts / (duration + 0.001)",
    "is_zero_payload": "1 if total_bytes == 0", "is_zero_duration": "1 if duration == 0", "has_dns": "1 if dns_qtype > 0",
    "has_http": "1 if http_method present", "has_ssl": "1 if ssl_version present",
    "dst_port_class": "well_known (<1024) / registered (<49152) / dynamic / unknown",
    "label": "TARGET (binary): 0 = normal, 1 = attack", "type": "TARGET (multiclass): normal or attack family",
}


def feature_dictionary() -> pd.DataFrame:
    rows = []
    for c in ["row_id"] + F.IDENTIFIER_COLS[:2] + ["dst_ip"] + F.RAW_NUMERIC + F.RAW_CATEGORICAL + F.TEXT_COLS + \
            F.ENGINEERED_NUMERIC + F.ENGINEERED_FLAGS + F.ENGINEERED_CATEGORICAL + LABEL_COLS:
        if c in [r["column"] for r in rows]:
            continue
        if c in LABEL_COLS:
            role, stage, dtype = "target", "label", "int" if c == "label" else "category"
        elif c == "row_id":
            role, stage, dtype = "metadata", "provenance", "int"
        elif c in F.IDENTIFIER_COLS or c == "dst_ip" or c in F.TEXT_COLS:
            role, stage, dtype = "metadata (excluded from model)", "raw", "string" if c != "src_port" else "int"
        elif c in F.RAW_NUMERIC:
            role, stage, dtype = "model input", "raw (1 of 33)", "float"
        elif c in F.RAW_CATEGORICAL:
            role, stage, dtype = "model input", "raw (1 of 33)", "category ('-' -> 'none')"
        elif c in F.ENGINEERED_CATEGORICAL:
            role, stage, dtype = "model input", "engineered (1 of 15)", "category"
        else:
            role, stage, dtype = "model input", "engineered (1 of 15)", "int flag" if c in F.ENGINEERED_FLAGS else "float"
        rows.append({"column": c, "role": role, "stage": stage, "dtype": dtype, "description": FIELD_DOCS.get(c, "")})
    return pd.DataFrame(rows)


def feature_schema(n_encoded: int | None = None) -> dict:
    return {
        "source": SOURCE_NAME,
        "raw_model_inputs": {"count": len(F.REQUIRED_INPUT_COLS), "numeric": F.RAW_NUMERIC, "categorical": F.RAW_CATEGORICAL},
        "engineered_features": {"count": len(F.ENGINEERED_NUMERIC + F.ENGINEERED_FLAGS + F.ENGINEERED_CATEGORICAL),
                                "numeric": F.ENGINEERED_NUMERIC, "flags": F.ENGINEERED_FLAGS, "categorical": F.ENGINEERED_CATEGORICAL},
        "pre_encoding_model_features": {"count": len(F.MODEL_FEATURES), "ordered": F.MODEL_FEATURES},
        "post_encoding_columns": {"count": n_encoded,
                                  "note": "log1p+StandardScaler on numerics, one-hot (min_frequency=20) on categoricals; "
                                          "fitted on the TRAIN split only inside the sklearn Pipeline"},
        "excluded_from_model": {"identifiers": F.IDENTIFIER_COLS + ["dst_ip"], "free_text": F.TEXT_COLS,
                                "reason": "identifiers memorise test-bed hosts (leakage); free text >83% empty & high-cardinality"},
        "targets": LABEL_COLS,
        "placeholder_policy": "'-' in categorical fields = 'not applicable' -> category 'none'; numeric parse errors -> NaN -> train median",
    }


def label_mapping(cleaned: pd.DataFrame) -> dict:
    tc = cleaned[F.TARGET_MULTI].value_counts()
    order = [t for t in TYPE_ORDER_DEFAULT if t in tc.index] + [t for t in tc.index if t not in TYPE_ORDER_DEFAULT]
    return {"label": {"0": "normal", "1": "attack"},
            "type": {t: {"id": i, "binary_label": int(t != "normal"), "count_cleaned": int(tc[t]),
                         "description": ATTACK_DESCRIPTIONS.get(t, "")} for i, t in enumerate(order)}}


# ----------------------------------------------------------------------------- AIE323 split (unchanged experimental protocol)
def aie323_split(cleaned: pd.DataFrame) -> pd.Series:
    """Reproduces EXACTLY the notebook's 80/20 split (stratified by type, random_state=42) on the
    de-duplicated data in source order. Returns a Series 'train'/'test' aligned to cleaned rows."""
    idx = np.arange(len(cleaned))
    tr, te = train_test_split(idx, test_size=AIE323_SPLIT["test_size"], stratify=cleaned[F.TARGET_MULTI],
                              random_state=AIE323_SPLIT["random_state"])
    s = pd.Series("train", index=cleaned.index)
    s.iloc[te] = "test"
    return s, te


# ----------------------------------------------------------------------------- HTML quality report
def _tbl(df: pd.DataFrame) -> str:
    return df.to_html(index=False, border=0, classes="t", float_format=lambda x: f"{x:,.4g}")


def quality_report_html(q: dict, title: str, split_summary: pd.DataFrame | None = None, extra_html: str = "") -> str:
    dash = pd.DataFrame({"column": list(q["dash_placeholder_pct"]), "% '-' placeholders": list(q["dash_placeholder_pct"].values())})
    cls = pd.DataFrame({"type": list(q["class_counts"]), "rows (cleaned)": list(q["class_counts"].values())})
    cards = [("Source rows", q["source_rows"]), ("Source columns", q["source_columns"]), ("Real NaN cells", q["real_nan_cells"]),
             ("Exact duplicates removed", q["exact_duplicate_rows_removed"]), ("Cleaned rows", q["cleaned_rows"]),
             ("Exact rows with conflicting labels", q["exact_conflicting_label_groups"]),
             ("Rows sharing a model-input vector", q["model_input_duplicate_rows"]),
             ("Model-input groups with >1 type", q["model_input_conflicting_groups"]),
             ("Attack share", f"{q['attack_share_pct']}%"), ("Imbalance (max/min class)", q["imbalance_ratio_max_min"])]
    card_html = "".join(f"<div class=c><b>{v:,}</b><span>{k}</span></div>" if isinstance(v, int) else
                        f"<div class=c><b>{v}</b><span>{k}</span></div>" for k, v in cards)
    split_html = f"<h2>Split summary</h2>{_tbl(split_summary)}" if split_summary is not None else ""
    return f"""<!DOCTYPE html><html><head><meta charset="utf-8"><title>{title}</title><style>
body{{font-family:system-ui,Segoe UI,Arial,sans-serif;max-width:1050px;margin:24px auto;color:#191919;padding:0 16px}}
h1{{color:#1b64be}} .g{{display:grid;grid-template-columns:repeat(5,1fr);gap:10px}}
.c{{border:1px solid #d6dbe1;border-radius:8px;padding:8px;text-align:center}} .c b{{display:block;font-size:20px;color:#1b64be}}
.c span{{font-size:12px;color:#666}} table.t{{border-collapse:collapse;margin:8px 0 18px;font-size:13px}}
table.t th,table.t td{{border:1px solid #d6dbe1;padding:3px 8px;text-align:left}} table.t th{{background:#e8f1fc}}
.note{{background:#fff1e8;border-left:4px solid #f47230;padding:8px 12px;font-size:14px}}</style></head><body>
<h1>{title}</h1><p>Source: {SOURCE_NAME}. Generated by <code>src/data_prep.py</code>.</p>
<div class=g>{card_html}</div>
<h2>Class distribution (after exact de-duplication)</h2>{_tbl(cls)}
<h2>Structural missingness: '-' placeholders per column (source file)</h2>
<p>No real NaN values exist; Zeek writes '-' when a field is not applicable. Categorical model fields map '-' to the category 'none'.</p>{_tbl(dash)}
<h2>Outliers (IQR rule, cleaned data)</h2><p>Outliers are kept: most are attacks. Models use log1p.</p>{_tbl(pd.DataFrame(q['outliers']))}
<div class=note><b>Model-input duplicates.</b> {q['model_input_duplicate_rows']:,} cleaned rows share their 33 model-input values with
another row (they differ only in IP/port/text fields). {q['model_input_conflicting_rows']:,} rows sit in
{q['model_input_conflicting_groups']} groups whose identical inputs carry different attack types (irreducible label noise).
A random row-level split therefore places identical inputs in train and test.</div>
{split_html}{extra_html}</body></html>"""


# ----------------------------------------------------------------------------- AIE323 export package
@dataclass
class PreparedData:
    raw_rows: int
    raw_cols: int
    source_sha256: str
    cleaned: pd.DataFrame
    dup_audit: pd.DataFrame
    quality: dict = field(default_factory=dict)


def prepare(source: Path | str = DEFAULT_SOURCE) -> PreparedData:
    raw = load_raw(source)
    probs = validate_source_schema(raw)
    if probs:
        raise ValueError("Source schema problems: " + "; ".join(probs))
    cleaned, audit = clean_dataset(raw)
    q = quality_audit(raw, cleaned, audit)
    return PreparedData(len(raw), raw.shape[1], sha256_file(Path(source)), cleaned, audit, q)


def aie323_export_zip(p: PreparedData, n_encoded: int | None = None, dest: Path | None = None) -> Path:
    """Build aie323_training_export.zip (written to disk, streamed member by member)."""
    dest = Path(dest or (ROOT / "exports" / "aie323_training_export.zip"))
    dest.parent.mkdir(parents=True, exist_ok=True)
    split, _ = aie323_split(p.cleaned)
    eng = engineered_features(p.cleaned)
    h = model_input_hash(p.cleaned)
    manifest = pd.DataFrame({"row_id": p.cleaned["row_id"], "split": split.values, "label": p.cleaned[F.TARGET_BINARY],
                             "type": p.cleaned[F.TARGET_MULTI], "model_input_hash": h.values.astype(str)})
    summ = manifest.groupby(["split", "type"]).size().unstack(0).fillna(0).astype(int).reset_index()
    tr_h = set(h[split.values == "train"])
    shared = int(h[split.values == "test"].isin(tr_h).sum())
    extra = (f"<h2>Known leakage risk of the AIE323 random split</h2><p>{shared:,} of {int((split == 'test').sum()):,} test rows "
             f"have an identical 33-field model-input vector in train. The AIE323 results were produced with this documented split "
             f"(kept unchanged so reported metrics stay reproducible). See the Graduation handover for a group-aware split.</p>")
    readme = f"""# AIE323 training export — TON_IoT network

Source: `{SOURCE_NAME}` (sha256 `{p.source_sha256[:16]}…`), {p.raw_rows:,} rows × {p.raw_cols} columns.
Produced by `src/data_prep.py` (same code as the Streamlit app and the deployed model pipelines).

| File | Content |
|---|---|
| cleaned_network_dataset.csv | {len(p.cleaned):,} rows: exact duplicates removed ({p.quality['exact_duplicate_rows_removed']:,}), '-' → 'none' in categorical model fields, numerics coerced. IPs/ports/text KEPT for audit (excluded from model inputs). `row_id` = row number in source. |
| engineered_network_features.csv | row_id + the 48 PRE-encoding model features (33 raw inputs + 15 engineered) + label + type. Not scaled / not one-hot. |
| train.csv / test.csv | cleaned rows of the AIE323 80/20 split (stratified by type, random_state=42) — identical to notebook 01. |
| split_manifest.csv | row_id → split, labels, model_input_hash. |
| feature_schema.json / feature_dictionary.csv / label_mapping.json | contracts and documentation. |
| duplicate_audit.csv | every exact-duplicate group: first row kept, number of copies. |
| data_quality_report.html | placeholders, duplicates, conflicts, outliers, class balance, split summary. |

Train {int((split == 'train').sum()):,} rows · Test {int((split == 'test').sum()):,} rows. No separate validation split was used in AIE323
(model selection used cross-validation inside train).

⚠️ Known limitation: {shared:,} test rows share an identical model-input vector with a train row (see report).
To feed `train.csv` to the deployed pipeline, pass the raw columns: the pipeline builds the 48 features itself.
Do NOT pass `engineered_network_features.csv` into `make_pipeline` (it expects the 33 raw inputs).
"""
    with zipfile.ZipFile(dest, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as z:
        base = "aie323_training_export/"
        z.writestr(base + "cleaned_network_dataset.csv", p.cleaned.to_csv(index=False))
        z.writestr(base + "engineered_network_features.csv", eng.to_csv(index=False))
        z.writestr(base + "train.csv", p.cleaned[split.values == "train"].to_csv(index=False))
        z.writestr(base + "test.csv", p.cleaned[split.values == "test"].to_csv(index=False))
        z.writestr(base + "feature_schema.json", json.dumps(feature_schema(n_encoded), indent=2))
        z.writestr(base + "feature_dictionary.csv", feature_dictionary().to_csv(index=False))
        z.writestr(base + "label_mapping.json", json.dumps(label_mapping(p.cleaned), indent=2))
        z.writestr(base + "data_quality_report.html",
                   quality_report_html(p.quality, "AIE323 — data quality report", summ, extra))
        z.writestr(base + "duplicate_audit.csv", p.dup_audit.to_csv(index=False))
        z.writestr(base + "split_manifest.csv", manifest.to_csv(index=False))
        z.writestr(base + "README.md", readme)
    return dest
