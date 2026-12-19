"""Memory-efficient, chunked scoring of uploaded traffic files (CSV or CSV.GZ).

Flow: header check → read in chunks → validate chunk → deployed pipelines (binary, multiclass, Isolation Forest)
→ append chunk to an output CSV + CSV.GZ on disk → aggregate small summary arrays.
Only one chunk of input and output is in memory at a time. Nothing is fitted on uploaded data:
the saved pipelines already contain the training-time preprocessing.
"""
from __future__ import annotations

import gzip
import io
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_score, recall_score

from src import features as F
from src.whatif import score_flows

PRED_COLS = ["p_attack", "pred_label", "pred_type", "type_confidence", "anomaly_score", "anomaly_flag", "risk_level",
             "score_status"]
RISK_ORDER = ["Critical", "High", "Medium", "Low"]
INDEX_COLS = ["src_ip", "dst_ip", "proto", "service", "conn_state", "dst_port", "src_bytes", "dst_bytes", "p_attack",
              "pred_type", "type_confidence", "anomaly_score", "anomaly_flag", "risk_level", "type", "score_status"]


def read_scored_row(csv_path: str, row_number: int) -> pd.Series:
    """Read ONE full row (all original columns + predictions) back from the scored CSV on disk."""
    r = pd.read_csv(csv_path, skiprows=range(1, row_number + 1), nrows=1, low_memory=False).iloc[0]
    return pd.concat([pd.Series({"row_number": int(row_number)}, dtype=object), r])


def risk_levels(p_attack, anomaly_flag, threshold: float = 0.5) -> np.ndarray:
    """Analyst triage from the two model outputs (no extra model):
    Critical = P(attack) >= 0.9 AND anomalous · High = P >= 0.9, or P >= threshold AND anomalous ·
    Medium = P >= threshold, or anomalous only · Low = otherwise."""
    p = np.asarray(p_attack, dtype=float)
    a = np.asarray(anomaly_flag, dtype=float) > 0
    out = np.select([(p >= 0.9) & a, (p >= 0.9) | ((p >= threshold) & a), (p >= threshold) | a], ["Critical", "High", "Medium"], "Low")
    return np.where(np.isnan(p), "", out)
DEFAULT_CHUNKSIZE = 25_000


@dataclass
class ScoreResult:
    file_name: str
    file_size_bytes: int
    threshold: float
    chunksize: int
    total_rows: int = 0
    scored_rows: int = 0
    failed_rows: int = 0
    n_chunks: int = 0
    seconds: float = 0.0
    columns: list = field(default_factory=list)
    warnings: dict = field(default_factory=dict)
    chunk_errors: list = field(default_factory=list)
    p_attack: np.ndarray | None = None
    pred_type: np.ndarray | None = None
    anomaly_flag: np.ndarray | None = None
    y_label: np.ndarray | None = None
    y_type: np.ndarray | None = None
    preview: pd.DataFrame | None = None
    hot: pd.DataFrame | None = None          # highest-risk flows collected across ALL chunks (detection feed)
    index: pd.DataFrame | None = None        # slim per-row table (no payload) for filtering & search in the UI
    csv_path: str | None = None
    gz_path: str | None = None
    ok: bool = False
    fatal_error: str | None = None
    iso_threshold: float | None = None       # anomaly threshold used for this scoring

    # ---------------------------------------------------------------- summaries (threshold can change after scoring)
    def counts(self, threshold: float | None = None) -> dict:
        t = self.threshold if threshold is None else threshold
        ok = ~np.isnan(self.p_attack)
        att = int((self.p_attack[ok] >= t).sum())
        return {"attack": att, "normal": int(ok.sum()) - att, "anomalies": int(np.nansum(self.anomaly_flag))}

    def risk_distribution(self, threshold: float | None = None) -> pd.Series:
        t = self.threshold if threshold is None else threshold
        r = pd.Series(risk_levels(self.p_attack, self.anomaly_flag, t))
        return r[r != ""].value_counts().reindex(RISK_ORDER).fillna(0).astype(int)

    def type_distribution(self) -> pd.Series:
        s = pd.Series(self.pred_type)
        return s[s != ""].value_counts()

    def has_binary_truth(self) -> bool:
        return self.y_label is not None

    def has_type_truth(self) -> bool:
        return self.y_type is not None

    def ground_truth_metrics(self, threshold: float | None = None, classes=None) -> dict:
        """Only computed when valid labels exist in the upload (never invented)."""
        t = self.threshold if threshold is None else threshold
        out = {}
        ok = ~np.isnan(self.p_attack)
        if self.y_label is not None:
            m = ok & ~np.isnan(self.y_label)
            y, pr = self.y_label[m].astype(int), (self.p_attack[m] >= t).astype(int)
            tn, fp, fn, tp = confusion_matrix(y, pr, labels=[0, 1]).ravel()
            out["binary"] = {"rows_evaluated": int(m.sum()), "precision": precision_score(y, pr, zero_division=0),
                             "recall": recall_score(y, pr, zero_division=0), "f1": f1_score(y, pr, zero_division=0),
                             "false_alarm_rate": fp / (fp + tn) if (fp + tn) else float("nan"),
                             "TP": int(tp), "FP": int(fp), "TN": int(tn), "FN": int(fn)}
        if self.y_type is not None:
            yt = pd.Series(self.y_type)
            m = ok & yt.notna().values & (yt.astype(str) != "").values
            if classes is not None:
                m &= yt.isin(list(classes)).values
            out["multiclass"] = {"rows_evaluated": int(m.sum()),
                                 "accuracy": accuracy_score(yt[m], self.pred_type[m]),
                                 "macro_f1": f1_score(yt[m], self.pred_type[m], average="macro", zero_division=0)}
        return out


def _is_gzip(name: str, head: bytes) -> bool:
    return name.lower().endswith(".gz") or head[:2] == b"\x1f\x8b"


def _open_text(source, name: str):
    """Return a binary file-like object positioned at 0 and the compression flag."""
    if isinstance(source, (str, Path)):
        f = open(source, "rb")
    else:
        f = source
        f.seek(0)
    head = f.read(2)
    f.seek(0)
    return f, ("gzip" if _is_gzip(name, head) else None)


def score_file(source, name: str, bin_model, mul_model, iso, out_dir: str | Path, threshold: float = 0.5,
               chunksize: int = DEFAULT_CHUNKSIZE, progress=None, preview_rows: int = 1000,
               max_rows: int | None = None) -> ScoreResult:
    """Score a whole file chunk by chunk. `progress(rows_done, message)` is called after each chunk."""
    t0 = time.time()
    size = (Path(source).stat().st_size if isinstance(source, (str, Path))
            else getattr(source, "size", None) or len(source.getbuffer()))
    res = ScoreResult(file_name=name, file_size_bytes=int(size), threshold=threshold, chunksize=chunksize,
                      iso_threshold=float(iso["threshold"]) if iso is not None else None)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = Path(name).name.replace(".csv.gz", "").replace(".gz", "").replace(".csv", "")
    csv_path, gz_path = out_dir / f"{stem}_scored.csv", out_dir / f"{stem}_scored.csv.gz"
    for p in (csv_path, gz_path):          # never leave a stale download from a previous run
        p.unlink(missing_ok=True)

    f, comp = _open_text(source, name)
    try:
        header = pd.read_csv(f, nrows=0, compression=comp).columns
        f.seek(0)
        errs = F.check_columns(header)
        if errs:
            res.fatal_error = "; ".join(errs)
            return res
        res.columns = [str(c).replace("\ufeff", "").strip() for c in header]
        has_label = F.TARGET_BINARY in res.columns
        has_type = F.TARGET_MULTI in res.columns
        p_list, t_list, a_list, yl_list, yt_list, hot_list, idx_list = [], [], [], [], [], [], []
        reader = pd.read_csv(f, chunksize=chunksize, low_memory=False, compression=comp)
        with open(csv_path, "w", newline="") as fc, gzip.open(gz_path, "wt", newline="", compresslevel=5) as fg:
            for i, chunk in enumerate(reader):
                chunk.columns = res.columns
                n = len(chunk)
                if max_rows is not None and res.total_rows + n > max_rows:
                    res.fatal_error = f"File exceeds the configured limit of {max_rows:,} rows."
                    break
                res.total_rows += n
                res.n_chunks += 1
                # labels are kept separately and NEVER passed to the models
                y_label = pd.to_numeric(chunk[F.TARGET_BINARY], errors="coerce") if has_label else None
                if y_label is not None:
                    y_label = y_label.where(y_label.isin([0, 1]))
                y_type = chunk[F.TARGET_MULTI].astype(str) if has_type else None
                inputs = chunk.drop(columns=[c for c in (F.TARGET_BINARY, F.TARGET_MULTI) if c in chunk.columns])
                clean, errors, warns = F.validate_input(inputs, max_rows=10**12)
                for w in warns:
                    key = w.split(" ", 1)[1] if w[0].isdigit() else w
                    cnt = int(w.split(" ", 1)[0]) if w[0].isdigit() else 1
                    res.warnings[key] = res.warnings.get(key, 0) + cnt
                out = chunk.copy()
                try:
                    if errors:
                        raise ValueError("; ".join(errors))
                    s = score_flows(clean, bin_model, mul_model, iso, threshold)
                    for c in PRED_COLS[:-2]:
                        out[c] = s[c].values
                    out["risk_level"] = risk_levels(s["p_attack"].values, s["anomaly_flag"].values, threshold)
                    out["score_status"] = "ok"
                    res.scored_rows += n
                except Exception as e:  # noqa: BLE001 — a bad chunk must not stop the file
                    for c in PRED_COLS[:-1]:
                        out[c] = np.nan
                    out["pred_type"] = ""
                    out["risk_level"] = ""
                    out["score_status"] = f"failed: {type(e).__name__}"
                    res.failed_rows += n
                    res.chunk_errors.append({"chunk": i, "first_row": res.total_rows - n, "rows": n, "error": str(e)[:300]})
                out.to_csv(fc, header=(i == 0), index=False)
                out.to_csv(fg, header=(i == 0), index=False)
                p_list.append(out["p_attack"].to_numpy(dtype=float))
                t_list.append(out["pred_type"].fillna("").astype(str).to_numpy())
                a_list.append(out["anomaly_flag"].to_numpy(dtype=float))
                if has_label:
                    yl_list.append(y_label.to_numpy(dtype=float))
                if has_type:
                    yt_list.append(y_type.to_numpy())
                if res.preview is None:
                    res.preview = out.head(preview_rows)
                slim = pd.DataFrame({"row_number": np.arange(res.total_rows - n, res.total_rows)})
                for c in INDEX_COLS:
                    if c in out.columns:
                        slim[c] = out[c].values
                idx_list.append(slim)
                hot = out[out["risk_level"].isin(["Critical", "High"])]
                if len(hot):
                    hot = hot.assign(row_number=hot.index + (res.total_rows - n) - hot.index.min() + (hot.index.min() - out.index.min()))
                    hot_list.append(hot.sort_values("p_attack", ascending=False).groupby("pred_type", sort=False).head(3))
                if progress:
                    progress(res.total_rows, f"chunk {i + 1}: {res.total_rows:,} rows processed")
                del chunk, out, inputs, clean
    finally:
        if isinstance(source, (str, Path)):
            f.close()
    if res.fatal_error:
        for p in (csv_path, gz_path):
            p.unlink(missing_ok=True)
        return res
    res.p_attack = np.concatenate(p_list) if p_list else np.array([])
    res.pred_type = np.concatenate(t_list) if t_list else np.array([])
    res.anomaly_flag = np.concatenate(a_list) if a_list else np.array([])
    res.y_label = np.concatenate(yl_list) if has_label and yl_list else None
    res.y_type = np.concatenate(yt_list) if has_type and yt_list else None
    res.index = pd.concat(idx_list, ignore_index=True) if idx_list else None
    if res.index is not None:
        for c in ("proto", "service", "conn_state", "pred_type", "risk_level", "src_ip", "dst_ip", "type"):
            if c in res.index.columns:
                res.index[c] = res.index[c].astype("category")
    if hot_list:
        h = pd.concat(hot_list, ignore_index=True)
        h["_r"] = h["risk_level"].map({"Critical": 0, "High": 1})
        res.hot = (h.sort_values(["_r", "p_attack"], ascending=[True, False]).groupby("pred_type", sort=False).head(2)
                   .drop(columns="_r").head(20))
    res.csv_path, res.gz_path = str(csv_path), str(gz_path)
    res.seconds = time.time() - t0
    res.ok = res.total_rows > 0 and res.scored_rows > 0
    return res
