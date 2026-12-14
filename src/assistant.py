"""Smart Data-Mining Assistant (Bonus Task 1).

Design: answers are *grounded*. Every answer is computed from
  (1) the cleaned dataset,            (2) artifacts/project_results.json (saved by the notebook),
  (3) the deployed models' test predictions, and (4) the user's uploaded + scored file (if any).
The grounded engine always produces the answer + the evidence table it used.
If an LLM key is configured, the LLM only *rephrases* that evidence (it is told to use nothing else),
so the assistant never invents numbers. Without a key, the grounded engine answers on its own.
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

TYPE_SYNONYMS = {
    "normal": ["normal", "benign", "legitimate", "طبيعي"],
    "backdoor": ["backdoor", "back door", "باك دور"],
    "ddos": ["ddos", "distributed denial", "distributed dos"],
    "dos": ["dos", "denial of service", "denial-of-service"],
    "injection": ["injection", "sql injection", "sqli", "code injection", "حقن"],
    "mitm": ["mitm", "man in the middle", "man-in-the-middle", "spoofing"],
    "password": ["password", "brute force", "brute-force", "credential", "باسورد", "كلمة المرور"],
    "ransomware": ["ransomware", "ransom", "فدية"],
    "scanning": ["scanning", "scan", "port scan", "probe", "probing", "مسح"],
    "xss": ["xss", "cross site", "cross-site"],
}
NUMERIC_ALIASES = {
    "duration": ["duration", "time", "long", "مدة"],
    "src_bytes": ["src_bytes", "source bytes", "bytes sent", "sent bytes", "payload sent"],
    "dst_bytes": ["dst_bytes", "destination bytes", "bytes received", "received bytes", "response bytes"],
    "src_pkts": ["src_pkts", "source packets", "packets sent", "sent packets"],
    "dst_pkts": ["dst_pkts", "destination packets", "packets received"],
    "src_ip_bytes": ["src_ip_bytes"],
    "dst_ip_bytes": ["dst_ip_bytes"],
}
MODEL_ALIASES = {
    "Random Forest": ["random forest", "rf", "forest"],
    "Decision Tree": ["decision tree", "tree", "dt"],
    "Logistic Regression": ["logistic", "logreg", "lr"],
    "Gaussian NB": ["naive bayes", "naïve bayes", "nb", "bayes"],
    "Dummy (baseline)": ["dummy", "baseline"],
}

SUGGESTED_QUESTIONS = [
    "How many records and attack types are in the dataset?",
    "Which model is best for binary detection and what are its precision and recall?",
    "What is the recall for mitm attacks?",
    "Which attack types are most often confused with each other?",
    "What are the most important features?",
    "Describe a typical ddos connection.",
    "How many false alarms does the detector produce?",
    "How well does Isolation Forest detect attacks without labels?",
    "Did PCA help compared to the original features?",
    "How many attacks were found in my uploaded file?",
]


@dataclass
class Answer:
    text: str
    intent: str
    evidence: pd.DataFrame | None = None
    facts: dict = field(default_factory=dict)


def _has(q, words):
    return any(re.search(r"(?<![a-z])" + re.escape(w) + r"(?![a-z])", q) for w in words)


def _pct(x):
    return f"{x * 100:.2f}%"


class ProjectAssistant:
    def __init__(self, results: dict, data: pd.DataFrame, test_preds: pd.DataFrame | None = None):
        self.r = results
        self.df = data
        self.tp = test_preds

    # ----------------------------------------------------------- parsing helpers
    def _types_in(self, q):
        found = []
        # check multi-word / specific names first so "ddos" is not also read as "dos"
        for t in sorted(TYPE_SYNONYMS, key=lambda k: -max(len(s) for s in TYPE_SYNONYMS[k])):
            for s in TYPE_SYNONYMS[t]:
                if _has(q, [s]):
                    if t == "dos" and _has(q, ["ddos", "distributed"]) and not re.search(r"(?<![a-z])dos(?![a-z])", q):
                        continue
                    found.append(t)
                    break
        return list(dict.fromkeys(found))

    def _numeric_in(self, q):
        return [c for c, al in NUMERIC_ALIASES.items() if _has(q, al)]

    def _model_in(self, q):
        return [m for m, al in MODEL_ALIASES.items() if _has(q, al)]

    # ----------------------------------------------------------- public
    def answer(self, question: str, uploaded: pd.DataFrame | None = None) -> Answer:
        q = question.lower().strip()
        if not q:
            return self._help()
        types, nums, models = self._types_in(q), self._numeric_in(q), self._model_in(q)
        task = "multiclass" if _has(q, ["multiclass", "multi-class", "category", "categories", "attack type classification", "family", "families"]) else "binary"

        if q in ("help", "?", "مساعدة") or _has(q, ["what can you", "what can i ask", "examples of questions", "help me"]):
            return self._help()
        if _has(q, ["upload", "uploaded", "my file", "my data", "my csv", "batch", "ملفي", "الملف"]):
            return self._uploaded(uploaded)
        if _has(q, ["isolation", "anomaly", "anomalies", "unsupervised", "dbscan", "cluster", "clusters", "clustering"]):
            return self._anomaly(q)
        if _has(q, ["pca", "principal", "dimensionality"]):
            return self._pca()
        if _has(q, ["leak", "leakage", "ip address", "ip addresses", "ablation", "drop", "dropped"]):
            return self._leakage()
        if _has(q, ["feature selection", "mutual information", "sfs", "sequential", "variance threshold", "selected features"]):
            return self._feature_selection()
        if _has(q, ["important", "importance", "feature", "features", "matter", "influential", "أهم"]):
            return self._importance(task)
        if _has(q, ["confuse", "confused", "confusion", "mistake", "mistaken", "misclassif", "mix up", "mixed up"]):
            return self._confusions()
        if _has(q, ["false alarm", "false alarms", "false positive", "false positives", "fp", "missed", "false negative", "threshold"]):
            return self._false_alarms(q)
        if types and _has(q, ["recall", "precision", "f1", "detect", "detected", "detection", "accuracy", "performance", "hardest", "well"]):
            return self._class_perf(types)
        if _has(q, ["hardest", "worst class", "weakest", "lowest recall", "most difficult"]):
            return self._class_perf([])
        if _has(q, ["best model", "which model", "compare model", "models", "model comparison", "algorithm", "algorithms",
                    "accuracy", "f1", "precision", "recall", "roc", "pr-auc", "auc", "baseline", "أفضل"]) or models:
            return self._models(task, models)
        if types and nums:
            return self._numeric_stat(types, nums, q)
        if types and _has(q, ["describe", "typical", "profile", "look like", "characteristic", "behave", "behaviour",
                              "behavior", "service", "protocol", "port", "ports", "conn_state", "state"]):
            return self._profile(types)
        if _has(q, ["how many", "count", "number of", "distribution", "most common", "least common", "rarest", "frequent",
                    "records", "rows", "size", "dataset", "عدد", "كام"]) or types:
            return self._counts(types, q)
        if _has(q, ["insight", "finding", "findings", "recommend", "recommendation"]):
            return self._insights()
        return Answer(
            "I can only answer from this project's data and results, and I could not match that question to them. "
            "Try one of the suggested questions (dataset counts, model metrics, per-class recall, confusions, feature "
            "importance, false alarms, PCA, Isolation Forest / DBSCAN, attack profiles, or your uploaded file).",
            "unknown")

    # ----------------------------------------------------------- intents
    def _help(self):
        ev = pd.DataFrame({"example question": SUGGESTED_QUESTIONS})
        return Answer("I answer questions using the project's real data, saved model results and your uploaded file. "
                      "Here are examples:", "help", ev)

    def _counts(self, types, q):
        vc = self.df["type"].value_counts()
        n = len(self.df)
        ev = pd.DataFrame({"type": vc.index, "records": vc.values, "share_%": (vc.values / n * 100).round(2)})
        d = self.r["dataset"]
        if types:
            parts = [f"**{t}**: {int(vc.get(t, 0)):,} records ({vc.get(t, 0) / n:.2%} of the cleaned data)" for t in types]
            text = "In the de-duplicated dataset: " + "; ".join(parts) + "."
            ev = ev[ev["type"].isin(types)]
        elif _has(q, ["least", "rarest", "smallest", "minority"]):
            text = f"The rarest class is **{vc.index[-1]}** with {vc.iloc[-1]:,} records ({vc.iloc[-1] / n:.2%})."
        elif _has(q, ["most common", "largest", "majority", "most frequent"]):
            atk = vc.drop("normal", errors="ignore")
            text = (f"The largest class is **{vc.index[0]}** ({vc.iloc[0]:,} records). Among attacks, the most frequent is "
                    f"**{atk.index[0]}** ({atk.iloc[0]:,}).")
        else:
            text = (f"The raw file has **{d['rows_raw']:,} rows × {d['columns_raw']} columns**. After removing "
                    f"{d['duplicates_removed']:,} exact duplicates, **{n:,} connections** remain: "
                    f"{(self.df['label'] == 1).mean():.1%} attacks and {(self.df['label'] == 0).mean():.1%} normal, "
                    f"across **{vc.size} classes** (normal + {vc.size - 1} attack types). The model was trained on "
                    f"{d['train_rows']:,} rows and tested on {d['test_rows']:,}.")
        return Answer(text, "counts", ev)

    def _numeric_stat(self, types, nums, q):
        rows = []
        for t in types:
            s = self.df[self.df["type"] == t]
            for c in nums:
                rows.append({"type": t, "feature": c, "median": s[c].median(), "mean": s[c].mean(),
                             "p90": s[c].quantile(.9), "n": len(s)})
        ev = pd.DataFrame(rows)
        stat = "mean" if _has(q, ["mean", "average", "avg", "متوسط"]) else "median"
        parts = [f"{r['type']} → {stat} {r['feature']} = {r[stat]:,.4g}" for _, r in ev.iterrows()]
        return Answer(f"Computed on the cleaned dataset ({stat}): " + "; ".join(parts) + ".", "numeric_stat", ev.round(6))

    def _profile(self, types):
        prof = pd.DataFrame(self.r["type_profile"]).set_index("type")
        ev = prof.loc[[t for t in types if t in prof.index]]
        parts = []
        for t, p in ev.iterrows():
            parts.append(
                f"**{t}** ({int(p['count']):,} flows): mostly `{p['top_proto']}` / service `{p['top_service']}` / "
                f"conn_state `{p['top_conn_state']}`, top destination ports {p['top_dst_ports']}; median duration "
                f"{p['duration']:.4g}s, median bytes sent {p['src_bytes']:.0f} and received {p['dst_bytes']:.0f}; "
                f"{p['pct_zero_payload']:.1f}% of its flows carry zero payload bytes.")
        return Answer(" ".join(parts), "profile", ev.reset_index())

    def _models(self, task, models):
        res = pd.DataFrame(self.r[task]["test"])
        best = self.r[task]["best_model"]
        if task == "binary":
            cols = ["model", "accuracy", "precision", "recall", "f1", "roc_auc", "pr_auc", "false_alarm_rate"]
            ev = res[cols].sort_values("f1", ascending=False)
            b = res.set_index("model").loc[best]
            base = res.set_index("model").loc["Dummy (baseline)"]
            text = (f"For **binary detection** the selected model is **{best}**: precision {b['precision']:.4f}, recall "
                    f"{b['recall']:.4f}, F1 {b['f1']:.4f}, PR-AUC {b['pr_auc']:.4f}, false-alarm rate {_pct(b['false_alarm_rate'])} "
                    f"on the held-out test set. The always-'attack' baseline has F1 {base['f1']:.4f} but a 100% false-alarm rate.")
        else:
            cols = ["model", "accuracy", "macro_f1", "balanced_acc", "mitm_recall", "xss_recall"]
            ev = res[cols].sort_values("macro_f1", ascending=False)
            b = res.set_index("model").loc[best]
            text = (f"For **multiclass** attack-type classification the selected model is **{best}** with macro-F1 "
                    f"{b['macro_f1']:.4f}, accuracy {b['accuracy']:.4f} and mitm recall {b['mitm_recall']:.4f} on the test set.")
        if models:
            sub = ev[ev["model"].str.contains("|".join(re.escape(m) for m in models))]
            if len(sub):
                ev = sub
                text += " Rows for the model(s) you asked about are shown below."
        return Answer(text, "models", ev.round(4))

    def _class_perf(self, types):
        pc = pd.DataFrame(self.r["multiclass"]["deployed_per_class"]).T
        pc.index.name = "type"
        pc = pc.rename(columns={"f1-score": "f1"})[["precision", "recall", "f1", "support"]]
        if types:
            ev = pc.loc[[t for t in types if t in pc.index]]
            parts = [f"**{t}**: recall {r.recall:.4f} (of {int(r.support):,} test flows), precision {r.precision:.4f}, F1 {r.f1:.4f}"
                     for t, r in ev.iterrows()]
            text = "Deployed multiclass model on the test set — " + "; ".join(parts) + "."
        else:
            ev = pc.sort_values("recall")
            w = ev.iloc[0]
            text = (f"The hardest class is **{ev.index[0]}** (recall {w.recall:.4f}, precision {w.precision:.4f}); "
                    f"the easiest is **{ev.index[-1]}** (recall {ev.iloc[-1].recall:.4f}).")
        return Answer(text, "class_perf", ev.reset_index().round(4))

    def _confusions(self):
        ev = pd.DataFrame(self.r["multiclass"]["top_confusions"])
        top = ev.iloc[0]
        text = (f"The most frequent confusion on the test set is **{top['actual']} predicted as {top['predicted as']}** "
                f"({int(top['count'])} flows). Other common pairs are listed below — they are mostly attacks that use the "
                f"same protocol/service and similar packet sizes.")
        return Answer(text, "confusions", ev)

    def _importance(self, task):
        imp = pd.Series(self.r["feature_importance"][task]).sort_values(ascending=False)
        ev = imp.head(12).rename("importance").reset_index().rename(columns={"index": "feature"})
        text = (f"Top features of the deployed {task} Random Forest (impurity importance; ask about 'multiclass' for the attack-type model): "
                + ", ".join(f"`{f}` ({v:.3f})" for f, v in imp.head(5).items()) + ".")
        return Answer(text, "importance", ev)

    def _false_alarms(self, q):
        m = self.r["binary"]["deployed_test_metrics"]
        tp = self.tp
        if tp is not None:   # recompute from the deployed model's saved test probabilities
            rows = []
            for t in np.round(np.arange(0.1, 0.91, 0.1), 2):
                pr = tp["p_attack"].values >= t
                y = tp["y_true"].values == 1
                rows.append({"threshold": t, "precision": round(float((pr & y).sum() / max(pr.sum(), 1)), 4),
                             "recall": round(float((pr & y).sum() / y.sum()), 4),
                             "FP": int((pr & ~y).sum()), "FN": int((~pr & y).sum())})
            thr = pd.DataFrame(rows)
        else:
            thr = pd.DataFrame(self.r["binary"]["threshold_table"])
        n_norm = int((tp["y_true"] == 0).sum()) if tp is not None else None
        text = (f"At the default threshold 0.5 the deployed binary model raises **{m['FP']} false alarms** out of "
                f"{n_norm:,} normal test flows (false-alarm rate {_pct(m['false_alarm_rate'])}) and misses **{m['FN']} attacks** "
                f"(missed-attack rate {_pct(m['missed_attack_rate'])}). Lowering the threshold catches more attacks but "
                f"creates more false alarms — see the table (use the What-If page to try any threshold).")
        return Answer(text, "false_alarms", thr[["threshold", "precision", "recall", "FP", "FN"]])

    def _anomaly(self, q):
        iso = self.r["isolation_forest"]
        db = self.r["dbscan"]
        if _has(q, ["dbscan", "cluster", "clusters", "clustering"]):
            ev = pd.DataFrame([db])
            text = (f"DBSCAN (eps={db['eps']}, min_samples={db['min_samples']}, 8,000-flow sample in 10 PCA dimensions) found "
                    f"**{db['n_clusters']} clusters** and labelled {db['noise_pct']}% of flows as noise. Size-weighted cluster purity "
                    f"w.r.t. attack type is {db['weighted_purity']}, and {db['attack_share_in_noise_pct']}% of the noise points are attacks.")
            return Answer(text, "dbscan", ev)
        m = iso["metrics"]
        ev = pd.Series(iso["detection_rate_by_type_pct"], name="% flagged").reset_index().rename(columns={"index": "type"})
        text = (f"Isolation Forest was trained **only on normal traffic** (no attack labels). On the test set it reaches ROC-AUC "
                f"{m['roc_auc']:.4f}, recall {m['recall']:.4f} and precision {m['precision']:.4f} with a false-alarm rate of "
                f"{_pct(m['false_alarm_rate'])} (alarm threshold = 90th percentile of normal scores). It is much weaker than the supervised "
                f"Random Forest — frequent attacks such as scans and floods look statistically 'normal'. Detection rate per type is below.")
        return Answer(text, "isolation_forest", ev)

    def _pca(self):
        p = self.r["pca"]
        ev = pd.DataFrame(p["comparison"])
        orig = ev[ev["representation"].str.startswith("original")]
        k95 = ev[ev["representation"] == f"PCA {p['k95']}"]
        rf_o = orig[orig["model"] == "Random Forest"]["test macro-F1"].iloc[0]
        rf_p = k95[k95["model"] == "Random Forest"]["test macro-F1"].iloc[0]
        text = (f"PCA needs **{p['k95']} components for 95%** of the variance (of {p['encoded_dim']} encoded columns). "
                f"With Random Forest, macro-F1 drops from {rf_o:.4f} (original features) to {rf_p:.4f} with {p['k95']} PCs, "
                f"so PCA did not improve accuracy here; trees already handle many features and PCA mixes the "
                f"interpretable features together.")
        return Answer(text, "pca", ev)

    def _leakage(self):
        ev = pd.DataFrame(self.r["ablation"])
        a = ev.iloc[0]
        c = ev[ev["setting"].str.contains("chosen")].iloc[0]
        text = (f"Keeping IP addresses and ports gives CV macro-F1 {a['CV macro-F1']:.4f}, versus {c['CV macro-F1']:.4f} after dropping "
                f"src_ip, dst_ip and src_port. The extra score comes from memorising which lab machines were attackers, which would "
                f"not transfer to another network, so those columns were dropped (data-leakage prevention). "
                f"Dropped columns: {', '.join(self.r['dataset']['dropped_columns'])}.")
        return Answer(text, "leakage", ev)

    def _feature_selection(self):
        ev = pd.DataFrame(self.r["feature_selection"])
        best = ev.sort_values("CV macro-F1", ascending=False).iloc[0]
        text = (f"Five feature sets were compared with the same Random Forest (3-fold CV on training data). Best: **{best['feature set']}** "
                f"(macro-F1 {best['CV macro-F1']:.4f}, {int(best['# columns'])} columns). Forward SFS chose: "
                f"{', '.join(self.r['sfs_selected'])}.")
        return Answer(text, "feature_selection", ev)

    def _insights(self):
        ins = self.r.get("insights", [])
        ev = pd.DataFrame({"insight": ins}) if ins else None
        return Answer("Key evidence-based findings of the project:" if ins else "No insights saved.", "insights", ev)

    def _uploaded(self, up):
        if up is None or "pred_type" not in up.columns:
            return Answer("No scored upload yet. Go to **Score Traffic**, upload a CSV (or load the sample) and press *Score*; "
                          "then ask me again.", "uploaded")
        n = len(up)
        n_att = int((up["pred_label"] == 1).sum())
        vc = up["pred_type"].value_counts()
        ev = pd.DataFrame({"predicted type": vc.index, "flows": vc.values, "share_%": (vc.values / n * 100).round(2)})
        n_anom = int(up["anomaly_flag"].sum()) if "anomaly_flag" in up.columns else None
        text = (f"In your uploaded file ({n:,} flows) the binary detector flags **{n_att:,} as attacks** ({n_att / n:.1%}). "
                f"Most common predicted type: **{vc.index[0]}** ({vc.iloc[0]:,})."
                + (f" Isolation Forest marks {n_anom:,} flows as anomalous." if n_anom is not None else ""))
        if "type" in up.columns:  # ground truth available (e.g. the sample file)
            acc = (up["type"] == up["pred_type"]).mean()
            text += f" Your file also contains true labels: type accuracy on it = {acc:.2%}."
        return Answer(text, "uploaded", ev)


# ----------------------------------------------------------------------------- optional LLM layer
def llm_rephrase(question: str, ans: Answer, api_key: str, base_url: str, model: str, timeout: int = 30) -> str:
    """Ask an OpenAI-compatible chat API to phrase the grounded answer. Facts come ONLY from the engine."""
    import requests

    evidence = ans.evidence.head(25).to_dict(orient="records") if ans.evidence is not None else []
    system = ("You are the data-mining assistant of a network-intrusion-detection project. Answer the user's question "
              "using ONLY the GROUNDED_ANSWER and EVIDENCE provided. Never invent numbers, models, or results. If the "
              "evidence does not answer the question, say so. Keep numbers exactly as given. Be concise (max 120 words). "
              "Reply in the same language as the question. Do not claim that model predictions prove causation.")
    user = (f"QUESTION: {question}\n\nGROUNDED_ANSWER: {ans.text}\n\nEVIDENCE (JSON): "
            f"{json.dumps(evidence, default=str)[:6000]}")
    r = requests.post(f"{base_url.rstrip('/')}/chat/completions",
                      headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
                      json={"model": model, "temperature": 0,
                            "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}]},
                      timeout=timeout)
    r.raise_for_status()
    return r.json()["choices"][0]["message"]["content"].strip()
