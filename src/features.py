"""Shared preprocessing for the Network Intrusion Detection project (TON_IoT network data).

The SAME code is used in the notebook (training) and in the Streamlit app (inference),
so the features a model sees at prediction time are built exactly like during training.
"""
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

TARGET_BINARY = "label"      # 0 = normal, 1 = attack
TARGET_MULTI = "type"        # normal / backdoor / ddos / dos / injection / mitm / password / ransomware / scanning / xss

# Dropped on purpose (see notebook section 4.2):
#  - IP addresses and the ephemeral source port identify machines of the lab test-bed,
#    not attack behaviour -> they leak the label and would not generalise to a new network.
#  - Free-text / near-unique strings (DNS names, URIs, certificates, user agents) are
#    high-cardinality and >83% empty.
IDENTIFIER_COLS = ["src_ip", "dst_ip", "src_port"]
TEXT_COLS = ["dns_query", "ssl_subject", "ssl_issuer", "http_uri", "http_user_agent", "weird_addl"]

RAW_NUMERIC = [
    "dst_port", "duration", "src_bytes", "dst_bytes", "missed_bytes", "src_pkts", "src_ip_bytes",
    "dst_pkts", "dst_ip_bytes", "dns_qclass", "dns_qtype", "dns_rcode",
    "http_request_body_len", "http_response_body_len", "http_status_code",
]
RAW_CATEGORICAL = [
    "proto", "service", "conn_state", "dns_AA", "dns_RD", "dns_RA", "dns_rejected",
    "ssl_version", "ssl_cipher", "ssl_resumed", "ssl_established", "http_trans_depth",
    "http_method", "http_version", "http_orig_mime_types", "http_resp_mime_types",
    "weird_name", "weird_notice",
]
ENGINEERED_NUMERIC = [
    "total_bytes", "total_pkts", "bytes_ratio", "pkts_ratio", "src_bytes_per_pkt",
    "dst_bytes_per_pkt", "src_header_overhead", "bytes_per_sec", "pkts_per_sec",
]
ENGINEERED_FLAGS = ["is_zero_payload", "has_dns", "has_http", "has_ssl", "is_zero_duration"]
ENGINEERED_CATEGORICAL = ["dst_port_class"]

NUMERIC_FEATURES = RAW_NUMERIC + ENGINEERED_NUMERIC + ENGINEERED_FLAGS
CATEGORICAL_FEATURES = RAW_CATEGORICAL + ENGINEERED_CATEGORICAL
MODEL_FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES
REQUIRED_INPUT_COLS = RAW_NUMERIC + RAW_CATEGORICAL   # what an uploaded CSV must contain


def clean_raw(df: pd.DataFrame, *, copy: bool = True) -> pd.DataFrame:
    """Fix column names, unify the '-' placeholder and enforce data types."""
    if copy:
        df = df.copy()
    df.columns = [str(c).replace("﻿", "").strip() for c in df.columns]
    for c in RAW_NUMERIC:
        if c in df.columns:
            df[c] = pd.to_numeric(df[c], errors="coerce")
    for c in RAW_CATEGORICAL:
        if c in df.columns:
            s = df[c].astype("string").str.strip()
            # '-' in Zeek logs means "field not applicable" (e.g. no DNS in a TCP flow) -> own category
            df[c] = s.fillna("none").replace({"-": "none", "": "none"}).astype(object)
    return df


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    """Engineered flow features (all computed row-by-row, so no leakage between rows)."""
    df = df.copy()
    eps = 1.0
    nonneg = lambda c: df[c].clip(lower=0)
    df["total_bytes"] = nonneg("src_bytes") + nonneg("dst_bytes")
    df["total_pkts"] = nonneg("src_pkts") + nonneg("dst_pkts")
    df["bytes_ratio"] = nonneg("src_bytes") / (nonneg("dst_bytes") + eps)
    df["pkts_ratio"] = nonneg("src_pkts") / (nonneg("dst_pkts") + eps)
    df["src_bytes_per_pkt"] = nonneg("src_ip_bytes") / (nonneg("src_pkts") + eps)
    df["dst_bytes_per_pkt"] = nonneg("dst_ip_bytes") / (nonneg("dst_pkts") + eps)
    df["src_header_overhead"] = (nonneg("src_ip_bytes") - nonneg("src_bytes")).clip(lower=0)
    dur = nonneg("duration")
    df["bytes_per_sec"] = df["total_bytes"] / (dur + 1e-3)
    df["pkts_per_sec"] = df["total_pkts"] / (dur + 1e-3)
    df["is_zero_payload"] = (df["total_bytes"] == 0).astype(int)
    df["is_zero_duration"] = (dur == 0).astype(int)
    df["has_dns"] = (df["dns_qtype"].fillna(0) > 0).astype(int)
    df["has_http"] = (df["http_method"].astype(str) != "none").astype(int)
    df["has_ssl"] = (df["ssl_version"].astype(str) != "none").astype(int)
    port = df["dst_port"].fillna(-1)
    df["dst_port_class"] = np.select(
        [port < 0, port < 1024, port < 49152], ["unknown", "well_known", "registered"], "dynamic"
    )
    return df


class FlowFeatureBuilder(BaseEstimator, TransformerMixin):
    """Pipeline step: raw Zeek/TON_IoT rows -> cleaned + engineered model features."""

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        out = add_features(clean_raw(X))
        return out[MODEL_FEATURES]


def _log1p_nonneg(X):
    return np.log1p(np.clip(X, 0, None))


def build_preprocessor(numeric=None, categorical=None, min_frequency=20):
    """log1p + standard scaling for skewed numerics, one-hot for categoricals.
    Fitted on the TRAINING split only (inside a Pipeline) to avoid leakage."""
    numeric = NUMERIC_FEATURES if numeric is None else numeric
    categorical = CATEGORICAL_FEATURES if categorical is None else categorical
    num_pipe = Pipeline([
        ("impute", SimpleImputer(strategy="median")),
        ("log", FunctionTransformer(_log1p_nonneg, feature_names_out="one-to-one")),
        ("scale", StandardScaler()),
    ])
    cat_pipe = Pipeline([
        ("impute", SimpleImputer(strategy="constant", fill_value="none")),
        ("onehot", OneHotEncoder(handle_unknown="infrequent_if_exist", min_frequency=min_frequency,
                                 sparse_output=False)),
    ])
    return ColumnTransformer([("num", num_pipe, numeric), ("cat", cat_pipe, categorical)],
                             verbose_feature_names_out=False)


def make_pipeline(model, **pre_kwargs):
    return Pipeline([("features", FlowFeatureBuilder()),
                     ("pre", build_preprocessor(**pre_kwargs)),
                     ("model", model)])


import os
# Optional resource limit (None = unlimited). Set NID_MAX_ROWS in the environment / Streamlit secrets to cap uploads.
MAX_ROWS = int(os.environ["NID_MAX_ROWS"]) if os.environ.get("NID_MAX_ROWS", "").isdigit() else None


def check_columns(columns) -> list[str]:
    """Header-only check used before chunked reading. Returns error messages (empty = OK)."""
    cols = [str(c).replace("\ufeff", "").strip() for c in columns]
    missing = [c for c in REQUIRED_INPUT_COLS if c not in cols]
    return ["Missing required columns: " + ", ".join(missing)] if missing else []


def validate_input(df: pd.DataFrame, max_rows: int | None = None):
    """Check an uploaded CSV (or one chunk of it) before scoring. Returns (clean_df, errors, warnings).
    There is no fixed row limit: `max_rows` (or env NID_MAX_ROWS) is an optional, configurable cap."""
    errors, warnings = [], []
    if df is None or len(df) == 0:
        return None, ["The file is empty."], warnings
    df = df.copy()
    df.columns = [str(c).replace("﻿", "").strip() for c in df.columns]
    errors += check_columns(df.columns)
    if errors:
        return None, errors, warnings
    for c in RAW_NUMERIC:
        bad = pd.to_numeric(df[c], errors="coerce").isna() & df[c].notna()
        if bad.any():
            warnings.append(f"{int(bad.sum())} non-numeric value(s) in '{c}' were treated as missing.")
        neg = (pd.to_numeric(df[c], errors="coerce") < 0).sum()
        if neg and c != "dst_port":
            warnings.append(f"{int(neg)} negative value(s) in '{c}' were clipped to 0.")
    cap = max_rows if max_rows is not None else MAX_ROWS
    if cap is not None and len(df) > cap:
        errors.append(f"File has {len(df):,} rows; this deployment is configured for at most {cap:,} rows (NID_MAX_ROWS).")
    return (None if errors else df), errors, warnings
