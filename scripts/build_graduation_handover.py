"""Build graduation_network_handover_v1/ — Graduation Project Phase 2 candidate dataset (ToN-IoT Network).

Reuses the SAME data-engineering code as AIE323 (src/data_prep.py + src/features.py). Only the split differs:
a group-aware, class-stratified 70/15/15 split where every group of rows with identical 33 model-input values
stays inside ONE split (no train/validation/test overlap of model inputs).

Usage:
    python scripts/build_graduation_handover.py [--source data/train_test_network.csv.gz] [--out graduation_network_handover_v1]
                                                [--search-dir DIR ...]
"""
from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src import data_prep as D  # noqa: E402
from src import features as F  # noqa: E402

SEED = 42
TARGETS = {"train": 0.70, "validation": 0.15, "test": 0.15}
VERSION = "v1"
PROCESSED_HINTS = ("processed", "network_dataset", "network_data")


def sha256(path: Path) -> str:
    return D.sha256_file(path)


def find_candidate_sources(dirs):
    """Inventory every CSV/Parquet file whose name suggests ToN-IoT network data (the nine Processed files)."""
    rows = []
    for d in dirs:
        d = Path(d)
        if not d.exists():
            continue
        for p in sorted(d.rglob("*")):
            if p.is_file() and p.suffix.lower() in (".csv", ".gz", ".parquet", ".zip") and \
                    any(k in p.name.lower() for k in PROCESSED_HINTS + ("network",)):
                rows.append({"path": str(p), "bytes": p.stat().st_size})
    return pd.DataFrame(rows, columns=["path", "bytes"])


def group_split(cleaned: pd.DataFrame, groups: pd.Series, seed: int = SEED) -> pd.Series:
    """Greedy class-stratified group assignment.
    For each class (= majority type of the group), groups are taken from largest to smallest (ties shuffled with `seed`)
    and assigned to the split with the largest remaining deficit vs its target share. Deterministic."""
    rng = np.random.default_rng(seed)
    g = pd.DataFrame({"g": groups.values, "t": cleaned["type"].values})
    info = g.groupby("g").agg(size=("t", "size"), maj=("t", lambda s: s.value_counts().index[0]))
    info["tie"] = rng.random(len(info))
    assign = {}
    for _, grp in info.groupby("maj"):
        total = grp["size"].sum()
        filled = {k: 0 for k in TARGETS}
        for gid, row in grp.sort_values(["size", "tie"], ascending=[False, True]).iterrows():
            k = max(TARGETS, key=lambda s: TARGETS[s] * total - filled[s])
            assign[gid] = k
            filled[k] += row["size"]
    return pd.Series(g["g"].map(assign).values, index=cleaned.index, name="split")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", default=str(D.DEFAULT_SOURCE))
    ap.add_argument("--out", default=str(ROOT / "graduation_network_handover_v1"))
    ap.add_argument("--search-dir", nargs="*", default=[str(ROOT / "data"), "/mnt/user-data/uploads", str(Path.home())])
    a = ap.parse_args()
    src, out = Path(a.source), Path(a.out)
    if out.exists():
        shutil.rmtree(out)
    for sub in ("source", "data", "metadata", "schema", "preprocessing", "reports"):
        (out / sub).mkdir(parents=True)

    # ---------------------------------------------------------------- 1. source inventory
    inv = find_candidate_sources(a.search_dir)
    processed = inv[inv["path"].str.lower().str.contains("processed")] if len(inv) else inv
    src_sha = sha256(src)
    inv_rows = [{"path": str(src.relative_to(ROOT)) if src.is_relative_to(ROOT) else str(src), "bytes": src.stat().st_size,
                 "sha256": src_sha, "role": "USED: ToN-IoT Network train_test subset", "status": "available"}]
    for _, r in inv.iterrows():
        if Path(r["path"]).resolve() != src.resolve():
            inv_rows.append({"path": r["path"], "bytes": int(r["bytes"]), "sha256": sha256(Path(r["path"])),
                             "role": "found by search, NOT used (duplicate copy or unrelated)", "status": "available"})
    if processed.empty:
        inv_rows.append({"path": "ToN-IoT Processed Network files (9 × ~150 MB, Network_dataset_1..9.csv)", "bytes": None, "sha256": None,
                         "role": "expected full Processed Network dataset", "status": "NOT PROVIDED in this workspace"})
    pd.DataFrame(inv_rows).to_csv(out / "source/file_inventory.csv", index=False)

    raw = D.load_raw(src)
    probs = D.validate_source_schema(raw)
    if probs:
        raise SystemExit("schema problems: " + "; ".join(probs))
    pd.DataFrame([{"file": src.name, "sha256": src_sha, "rows": len(raw), "columns": raw.shape[1],
                   "columns_list": "|".join(raw.columns), "label_values": "|".join(map(str, sorted(raw["label"].unique()))),
                   "type_values": "|".join(sorted(raw["type"].unique())), "provider": "UNSW Canberra Cyber Range — TON_IoT",
                   "subset": "train_test_network (official train/test subset, NOT the full Processed Network dataset)"}]
                 ).to_csv(out / "source/source_manifest.csv", index=False)

    # ---------------------------------------------------------------- 2. clean (shared code) + group-aware split
    cleaned, dup_audit = D.clean_dataset(raw)
    q = D.quality_audit(raw, cleaned, dup_audit)
    h = D.model_input_hash(cleaned)
    split = group_split(cleaned, h)
    cleaned = cleaned.assign(model_input_hash=h.values.astype(str))
    data_cols = ["row_id"] + F.REQUIRED_INPUT_COLS + D.LABEL_COLS
    meta_cols = ["row_id", "src_ip", "src_port", "dst_ip"] + F.TEXT_COLS + ["model_input_hash"]
    exact_copies = dup_audit.set_index("first_row_id")["copies_in_source"]
    for k in TARGETS:
        part = cleaned[split.values == k]
        part[data_cols].to_parquet(out / f"data/{k}.parquet", index=False)
        meta = part[meta_cols].assign(source_file=src.name, source_row_number=part["row_id"],
                                      exact_copies_in_source=part["row_id"].map(exact_copies).fillna(1).astype(int))
        meta.to_parquet(out / f"metadata/{k}_metadata.parquet", index=False)

    # ---------------------------------------------------------------- 3. schema
    (out / "schema/feature_schema.json").write_text(json.dumps(D.feature_schema(None), indent=2))
    D.feature_dictionary().to_csv(out / "schema/feature_dictionary.csv", index=False)
    (out / "schema/label_mapping.json").write_text(json.dumps(D.label_mapping(cleaned), indent=2))

    # ---------------------------------------------------------------- 4. preprocessing (same code, vendored verbatim)
    shutil.copy(ROOT / "src/features.py", out / "preprocessing/features.py")
    (out / "preprocessing/prepare_features.py").write_text(PREPARE_PY)
    (out / "preprocessing/preprocessing_config.json").write_text(json.dumps({
        "features_py_sha256": sha256(ROOT / "src/features.py"),
        "note": "features.py is a verbatim copy of src/features.py from the AIE323 repository (single implementation).",
        "raw_model_inputs": F.REQUIRED_INPUT_COLS, "engineered": F.ENGINEERED_NUMERIC + F.ENGINEERED_FLAGS + F.ENGINEERED_CATEGORICAL,
        "pre_encoding_features": F.MODEL_FEATURES,
        "numeric_transform": "median impute -> log1p(clip>=0) -> StandardScaler",
        "categorical_transform": "constant 'none' impute -> OneHotEncoder(handle_unknown='infrequent_if_exist', min_frequency=20)",
        "fit_on": "train.parquet ONLY", "split": {"strategy": "group-aware greedy, stratified by group majority type",
                                                   "group_key": "hash of the 33 raw model inputs", "targets": TARGETS, "seed": SEED},
        "excluded_from_model": F.IDENTIFIER_COLS + ["dst_ip"] + F.TEXT_COLS}, indent=2))

    # ---------------------------------------------------------------- 5. reports
    cls = pd.crosstab(cleaned["type"], split.values).reindex(columns=list(TARGETS)).fillna(0).astype(int)
    pct = (cls / cls.sum(axis=1).values[:, None] * 100).round(2).add_suffix("_%_of_class")
    class_dist = pd.concat([cls, pct], axis=1).reset_index().rename(columns={"index": "type"})
    class_dist.to_csv(out / "reports/class_distribution.csv", index=False)
    dup_audit.to_csv(out / "reports/duplicate_audit.csv", index=False)
    manifest_df = pd.DataFrame({"row_id": cleaned["row_id"], "split": split.values, "label": cleaned["label"],
                                "type": cleaned["type"], "model_input_hash": cleaned["model_input_hash"]})
    manifest_df.to_csv(out / "reports/split_manifest.csv", index=False)
    sets = {k: set(cleaned["model_input_hash"][split.values == k]) for k in TARGETS}
    overlaps = {f"{x}∩{y}": len(sets[x] & sets[y]) for x, y in [("train", "validation"), ("train", "test"), ("validation", "test")]}
    ip = {k: set(cleaned["src_ip"][split.values == k]) for k in TARGETS}
    ip_overlap = len(ip["train"] & ip["test"])
    summary = pd.DataFrame([{"split": k, "rows": int((split == k).sum()), "share_%": round(float((split == k).mean() * 100), 2),
                             "attack_%": round(float(cleaned.loc[split.values == k, "label"].mean() * 100), 2),
                             "groups": len(sets[k])} for k in TARGETS])
    (out / "reports/data_quality_report.html").write_text(D.quality_report_html(q, "Graduation handover v1 — data quality report", summary))
    (out / "reports/leakage_report.md").write_text(f"""# Leakage-control report — graduation_network_handover_v1

| Check | Result |
|---|---|
| Exact duplicate rows removed before splitting | {q['exact_duplicate_rows_removed']:,} |
| Exact duplicates left across splits | 0 (removed globally) |
| Identical 33-field model-input vectors shared between splits | {overlaps} → **0 by construction** (group-aware split) |
| Groups whose identical inputs carry different `type` | {q['model_input_conflicting_groups']} groups / {q['model_input_conflicting_rows']:,} rows — kept in one split each; irreducible label noise |
| Source IPs present in both train and test | {ip_overlap} — IPs are **metadata only** and must never be model inputs |
| Labels in model inputs | none: `label`/`type` are separate target columns |
| Preprocessing fitted on | train only (`prepare_features.py`) |

## Why group-aware?
{q['model_input_duplicate_rows']:,} of {q['cleaned_rows']:,} cleaned rows share all 33 model inputs with another row
(they differ only in IP/port/free text). A row-level random split (as used in AIE323) puts ~48% of test rows' exact input
vectors into train. Here every such group lives in a single split.

## Known limitations
* **Subset only**: built from `train_test_network.csv` ({q['source_rows']:,} rows). The nine ToN-IoT *Processed Network*
  files were **not available**; this is NOT the complete Processed Network dataset.
* **No session/time identifiers** in this subset (no `ts`, no `uid`), so true session-aware or temporal splitting is impossible;
  the model-input hash is the best available grouping key. Flows of one attack campaign with *different* inputs may still fall
  into different splits.
* Groups are indivisible, so per-class split shares deviate slightly from 70/15/15 (see class_distribution.csv); the largest group
  (xss, 5,382 identical rows) is entirely in train.
""")

    # ---------------------------------------------------------------- 6. README + manifest + checksums
    counts = {k: int((split == k).sum()) for k in TARGETS}
    (out / "README.md").write_text(README.format(src=src.name, sha=src_sha[:16], rows=q["source_rows"], cleaned=q["cleaned_rows"],
                                                  dups=q["exact_duplicate_rows_removed"], **counts,
                                                  date=dt.date.today().isoformat()))
    manifest = {"package": "graduation_network_handover_v1", "dataset": "ToN-IoT Network", "version": VERSION,
                "status": "CANDIDATE — built from the train_test_network subset; the nine Processed Network files were not provided",
                "created": dt.datetime.now().isoformat(timespec="seconds"), "source_sha256": src_sha,
                "rows": {"source": q["source_rows"], "cleaned": q["cleaned_rows"], **counts},
                "model_inputs": len(F.REQUIRED_INPUT_COLS), "targets": D.LABEL_COLS,
                "split": {"strategy": "group-aware stratified greedy", "targets": TARGETS, "seed": SEED, "cross_split_input_overlap": overlaps},
                "separate_from": "AIE323 results (different split; do not compare metrics directly)",
                "built_by": "scripts/build_graduation_handover.py (AIE323 repo)"}
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False))
    lines = [f"{sha256(p)}  {p.relative_to(out).as_posix()}" for p in sorted(out.rglob("*")) if p.is_file()
             and p.name != "checksums.sha256"]
    (out / "source/checksums.sha256").write_text("\n".join(lines) + "\n")
    print(json.dumps(manifest, indent=2, ensure_ascii=False))
    print(class_dist.to_string(index=False))


PREPARE_PY = '''"""Reproduce the approved feature preparation for the graduation handover.

    from preprocessing.prepare_features import load_split, build_features, fit_preprocessor
    tr, va, te = load_split("train"), load_split("validation"), load_split("test")
    pre = fit_preprocessor(tr)                       # learned on TRAIN only
    X_tr = pre.transform(build_features(tr)); X_va = pre.transform(build_features(va))
    y_tr = tr["label"]  (or tr["type"])

`features.py` is a verbatim copy of the AIE323 repository's src/features.py (see preprocessing_config.json for its sha256).
"""
from pathlib import Path
import sys

import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import features as F  # noqa: E402

PKG = HERE.parent


def load_split(name: str, with_metadata: bool = False) -> pd.DataFrame:
    df = pd.read_parquet(PKG / "data" / f"{name}.parquet")
    if with_metadata:
        df = df.merge(pd.read_parquet(PKG / "metadata" / f"{name}_metadata.parquet"), on="row_id", how="left")
    return df


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    """33 raw inputs -> 48 pre-encoding features (deterministic, row-wise: no fitting)."""
    return F.FlowFeatureBuilder().transform(df[F.REQUIRED_INPUT_COLS])


def fit_preprocessor(train_df: pd.DataFrame):
    """log1p + StandardScaler / one-hot, FITTED ON TRAIN ONLY. Returns a fitted ColumnTransformer."""
    pre = F.build_preprocessor()
    pre.fit(build_features(train_df))
    return pre


if __name__ == "__main__":
    tr, va, te = (load_split(s) for s in ("train", "validation", "test"))
    pre = fit_preprocessor(tr)
    for n, d in (("train", tr), ("validation", va), ("test", te)):
        X = pre.transform(build_features(d))
        print(f"{n:10s} rows={len(d):7,d}  pre-encoding={build_features(d).shape[1]}  encoded={X.shape[1]}  attack%={d['label'].mean():.1%}")
'''

README = """# graduation_network_handover_v1 — ToN-IoT Network (CANDIDATE)

**Status: candidate dataset handover for Graduation Project Phase 2 (ToN-IoT Network only).**
Built on {date} from `{src}` (sha256 `{sha}…`). The nine *Processed Network* files (~150 MB each) were **not available**,
so this package covers the official **train_test subset only** — it is not the complete Processed Network dataset.
ToN-IoT IoT and MQTTset are separate datasets and are not included here.

## Contents
| Path | What |
|---|---|
| `data/{{train,validation,test}}.parquet` | `row_id` + the **33 raw model-input columns** (cleaned: '-' → 'none', numerics coerced) + `label` + `type` |
| `metadata/*_metadata.parquet` | operational fields kept OUT of the model inputs: IPs, source port, free-text fields, source row number, exact-copy count, model_input_hash |
| `schema/` | feature_schema.json (33 → 48 → encoded), feature_dictionary.csv, label_mapping.json |
| `preprocessing/` | `features.py` (verbatim AIE323 implementation), `prepare_features.py`, `preprocessing_config.json` |
| `reports/` | data_quality_report.html, class_distribution.csv, duplicate_audit.csv, split_manifest.csv, leakage_report.md |
| `source/` | file_inventory.csv, source_manifest.csv, checksums.sha256 |

## Numbers
Source {rows:,} rows → {dups:,} exact duplicates removed → **{cleaned:,}** rows.
Split: **train {train:,} · validation {validation:,} · test {test:,}** (group-aware, stratified, seed 42).

## Quick start
```python
import sys; sys.path.insert(0, "graduation_network_handover_v1")
from preprocessing.prepare_features import load_split, build_features, fit_preprocessor
tr, va = load_split("train"), load_split("validation")
pre = fit_preprocessor(tr)                          # fit on train only
X_tr, y_tr = pre.transform(build_features(tr)), tr["type"]
X_va, y_va = pre.transform(build_features(va)), va["type"]
```
Requires pandas, numpy, scikit-learn (same versions as the AIE323 repo) and pyarrow.

## Rules for the model developer
1. Never use metadata columns (IPs, ports, text, hashes) as features.
2. Fit any learned transformation on `train` only; tune on `validation`; touch `test` once.
3. Report metrics per class (mitm is rare); keep `label` and `type` as targets only.
4. This split differs from the AIE323 split — do not compare its metrics with the AIE323 report.

See `reports/leakage_report.md` for limitations (no session/time identifiers in this subset).
"""

if __name__ == "__main__":
    main()
