# 🛡️ Full technical documentation

[← Back to the short README](../README.md)

## IoT Network Intrusion & Cyberattack Detection

**AIE323 Data Mining — Final Project (Project 4: Network Intrusion & Cyberattack Detection)**
Alamein International University · Faculty of Computer Science & Engineering

An end-to-end data-mining application that detects malicious network connections in IoT traffic (binary: *normal vs attack*),
recognises the attack family (multiclass: 9 attack types + normal), and discovers anomalies without labels. Trained models are
served in an interactive **Streamlit** network-security dashboard that scores uploaded traffic, explains results, and includes the two
bonus features: a **grounded AI data-mining assistant** and a **What-If simulator**.

[![tests](https://github.com/YusufWardany/ton-iot-network-intrusion-detection-attack-analytics/actions/workflows/tests.yml/badge.svg)](https://github.com/YusufWardany/ton-iot-network-intrusion-detection-attack-analytics/actions/workflows/tests.yml)
![Python](https://img.shields.io/badge/python-3.13-blue)
![Streamlit](https://img.shields.io/badge/streamlit-1.68-ff4b4b)

🔗 **Live app:** https://yusufwardany-ton-iot-network-intrusion-detection-att-app-3fjv28.streamlit.app &nbsp;·&nbsp; 📄 **Report:** [`report/Project_Report.pdf`](../report/Project_Report.pdf)

---

## Dashboard preview
_Screenshots of the running app (13 pages in total; the ten main ones are shown)._

<table>
  <tr>
    <td width="50%" valign="top">
      <img src="screenshots/01-overview.png" alt="Overview dashboard"><br>
      <b>Overview dashboard</b> — System status, threat level, KPI cards, traffic timeline and a mini What-If simulator.
    </td>
    <td width="50%" valign="top">
      <img src="screenshots/02-live-replay.png" alt="Live traffic replay"><br>
      <b>Live traffic replay</b> — Real flows streamed through the deployed models at 200 flows/s, crossing from attack traffic into the benign phase.
    </td>
  </tr>
  <tr>
    <td width="50%" valign="top">
      <img src="screenshots/03-score-traffic.png" alt="Score traffic"><br>
      <b>Score traffic</b> — Chunked CSV scoring with risk triage, predicted attack types and ground-truth metrics (bundled labelled demo file).
    </td>
    <td width="50%" valign="top">
      <img src="screenshots/04-alert-center.png" alt="Alert center"><br>
      <b>Alert center</b> — Critical/High alerts from scoring and replay with filters, acknowledge and CSV export.
    </td>
  </tr>
  <tr>
    <td width="50%" valign="top">
      <img src="screenshots/05-anomaly-detection.png" alt="Anomaly detection"><br>
      <b>Anomaly detection</b> — Isolation Forest: recall vs false alarms for each threshold percentile.
    </td>
    <td width="50%" valign="top">
      <img src="screenshots/06-attack-classifier.png" alt="Attack-type classifier"><br>
      <b>Attack-type classifier</b> — Per-class recall, confusion matrix and model comparison for the 10 traffic classes.
    </td>
  </tr>
  <tr>
    <td width="50%" valign="top">
      <img src="screenshots/07-whatif.png" alt="What-If simulator"><br>
      <b>What-If simulator</b> — Modify a real flow and compare original vs modified predictions, with consistency checks.
    </td>
    <td width="50%" valign="top">
      <img src="screenshots/08-ai-assistant.png" alt="AI assistant"><br>
      <b>AI assistant</b> — Grounded answers computed from the data and saved results, shown with evidence and a chart.
    </td>
  </tr>
  <tr>
    <td width="50%" valign="top">
      <img src="screenshots/09-eda-features.png" alt="EDA &amp; features"><br>
      <b>EDA &amp; features</b> — Dataset cards, data quality and the 12 EDA figure groups.
    </td>
    <td width="50%" valign="top">
      <img src="screenshots/10-model-performance.png" alt="Model performance"><br>
      <b>Model performance</b> — Binary results for all candidate models, threshold trade-off, leakage check and PCA.
    </td>
  </tr>
</table>

---

## 1. Dataset
**TON_IoT network dataset** — `train_test_network.csv` (UNSW Canberra Cyber Range & IoT Labs, Moustafa et al., 2020), the
same lab that produced UNSW-NB15. 211,043 Zeek connection records × 44 columns; 20,569 exact duplicates removed → 190,474 flows.

| Target | Values |
|---|---|
| `label` | 0 = normal, 1 = attack (77.9% attacks after de-duplication) |
| `type`  | normal, scanning, ddos, injection, password, dos, backdoor, xss, ransomware, mitm (1,041 rows) |

## 2. Results (held-out stratified test set, 38,095 flows)

| Task | Best model | Key test metrics |
|---|---|---|
| Binary detection | Random Forest | F1 **0.9991** · precision 0.9987 · recall 0.9994 · PR-AUC ≈ 1.000 · false-alarm rate **0.45%** |
| Attack type (10 classes) | Random Forest (tuned) | macro-F1 **0.968** · accuracy 0.988 · mitm recall 0.82 |
| Baseline | Dummy (most frequent) | F1 0.876 with a 100% false-alarm rate; macro-F1 0.036 |
| Unsupervised | Isolation Forest (trained on normal only) | ROC-AUC 0.905; 83% recall at 10% false alarms (only 6.7% at 5%) |

Also compared: Gaussian Naïve Bayes, Logistic Regression, Decision Tree (Gini/entropy), class weighting vs SMOTE, PCA (2–26
components) vs original features, DBSCAN, and filter / wrapper / embedded feature selection. A leakage experiment shows that keeping IP
addresses inflates macro-F1 from 0.962 to 0.983, so identifiers are excluded.

## 3. Repository structure
```
├── app.py                         # Streamlit router: sidebar navigation (13 pages) → views/<page>.py
├── views/                         # one module per page (overview, replay, score, alerts, anomaly, classifier, whatif,
│                                  #   assistant, eda_features, performance, export, settings, about) + common widgets
├── src/
│   ├── features.py                # model preprocessing: cleaning of '-', 15 engineered features, encoding (training == inference)
│   ├── data_prep.py               # shared data engineering: de-duplication, audits, exports, AIE323 split, dictionary/schema
│   ├── eda.py                     # the 12 EDA figure groups of notebook 01 (Plotly) + data-driven interpretations
│   ├── scoring.py                 # chunked scoring of CSV / CSV.GZ files of any size, risk levels, per-row index
│   ├── explain.py                 # "why was this flow flagged": exact decision-path decomposition of the Random Forests
│   ├── alerts.py                  # alert store (acknowledge-only, auditable) + recommended action per attack type
│   ├── replay.py                  # live traffic replay engine (real flows through the real models, simulated time)
│   ├── report.py                  # one-click PDF security report (reportlab)
│   ├── ctx.py · ui.py             # shared state/loaders · dark theme, KPI cards, plotly template
│   ├── assistant.py               # Bonus 1: grounded data-mining assistant (English + Arabic, optional LLM phrasing)
│   └── whatif.py                  # Bonus 2: what-if helpers, typical-flow presets, sensitivity sweep, consistency checks
├── scripts/
│   ├── precompute_dashboard.py    # reference scoring of the source file → artifacts/dashboard_summary.json
│   ├── verify_model_versions.py   # re-derives candidate vs deployed metrics → artifacts/model_versions.json
│   └── build_graduation_handover.py   # Graduation Phase-2 ToN-IoT Network handover package
├── notebooks/                     # 01 full workflow · 02 bonus verification
├── .github/workflows/tests.yml    # CI: unit tests + smoke test of all 13 pages on every push
├── models/  artifacts/  data/  report/  tests/
├── docs/screenshots/              # dashboard screenshots shown in this README
└── requirements.txt               # app (pinned) · requirements-notebook.txt (notebooks, tests, pyarrow)
```

## 4. Run locally
```bash
git clone https://github.com/YusufWardany/ton-iot-network-intrusion-detection-attack-analytics.git
cd ton-iot-network-intrusion-detection-attack-analytics
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py
```
Run the tests (36, incl. full-file scoring, explanations, alerts, replay and the PDF report): `pip install -r requirements-notebook.txt && python -m pytest -q tests/`

## 5. Re-train on Google Colab
1. Open `notebooks/01_Network_Intrusion_Detection.ipynb` in Colab (File ▸ Upload notebook, or open from GitHub).
2. `Runtime ▸ Run all` and upload `train_test_network.csv` when asked (≈ 10–15 min on a CPU runtime).
3. The last cell downloads `app_artifacts.zip` (`models/`, `artifacts/`, `src/`). Replace those folders in the repo.
4. ⚠️ The `.joblib` files must be loaded with the **same scikit-learn version** that created them. The notebook prints the
   versions in `artifacts/project_results.json → versions`; update `scikit-learn==…` in `requirements.txt` to match Colab's.

## 6. Deploy (Streamlit Community Cloud — free)
1. Make sure the code is pushed to the public GitHub repository (`main` branch).
2. Go to <https://share.streamlit.io> ▸ **Create app** ▸ *Deploy a public app from GitHub* and fill in:
   - **Repository:** `YusufWardany/ton-iot-network-intrusion-detection-attack-analytics`
   - **Branch:** `main` &nbsp;·&nbsp; **Main file path:** `app.py`
   - **App URL:** choose a custom subdomain
   - **Advanced settings ▸ Python version:** `3.13` (the version used by the CI)
3. *(Optional, Bonus 1)* In **Advanced settings ▸ Secrets** (later: **App settings ▸ Secrets**) paste:
   ```toml
   LLM_API_KEY = "…"                       # any OpenAI-compatible key, e.g. a free Groq key
   LLM_BASE_URL = "https://api.groq.com/openai/v1"
   LLM_MODEL = "llama-3.1-8b-instant"
   ```
   Without a key the assistant still works (grounded engine only). Never commit the real `secrets.toml`.
4. Click **Deploy**. The first start installs the pinned `requirements.txt` and takes a few minutes; every later `git push` to `main` redeploys automatically.

> **Resources:** with the heaviest pages visited (EDA, scoring, What-If, anomaly detection) one session uses roughly 1.6 GB of RAM; Community Cloud allows up to 2.7 GB per app. Apps without traffic for 12 hours go to sleep and wake on the next visit.

## 7. Using the app
Every page has the same header: **search** (filters flow/alert tables; from other pages it jumps to the Alert center) and an
**alert bell** with the number of unacknowledged alerts. The sidebar **decision threshold** applies to every page.

| Page | What it does |
|---|---|
| Overview dashboard | System status strip, threat level, KPI cards, traffic timeline, mini What-If, top features, mini assistant, intrusion log (filter, select, acknowledge, CSV), **one-click PDF report**, *Run live replay* |
| Live traffic replay | Streams real flows (source file in order, or the held-out test set) through the real models at 5–200 flows/s: live KPIs, rolling chart, attack types, console feed; Critical flows become alerts. Time is simulated (the data has no timestamps) |
| Score traffic | Upload **CSV/CSV.GZ of any size** → chunked scoring → counts, risk triage, charts, detection feed, ground-truth metrics only when valid labels exist, **flow explorer** (filter all rows by risk/type/protocol/port → row detail + *why was this flagged*), CSV/CSV.GZ downloads, session history of the last files; manual single-flow form with explanation |
| Alert center | All Critical/High alerts from scoring and replay: filters, acknowledge selected/all, CSV export, investigation panel (flow, explanation, recommended action) |
| Anomaly detection | Isolation Forest: recall vs false alarms for each threshold percentile, per-type detection, DBSCAN, score histogram of your file |
| Attack-type classifier | Per-class recall, confusion matrix (% or counts), top confusions, model comparison |
| What-If simulator | ① modify a real flow or a *typical flow* preset ② sensitivity sweep of one feature ③ compare saved scenarios ④ decision threshold (apply to the app) ⑤ batch transformation |
| AI assistant | Grounded answers with evidence (English or Arabic), follow-up questions, mini chart of the evidence, chat export (Markdown) |
| EDA & features | Dataset cards, data quality, **all 12 EDA figure groups** with interpretation + security significance, feature importance (binary/multiclass), feature selection, insights, attack profiles |
| Model performance | Binary results, threshold trade-off, model versions (notebook candidate vs deployed), leakage + near-duplicate check, PCA |
| Data export | `cleaned_network_dataset.csv`, `engineered_network_features.csv`, `aie323_training_export.zip`, data dictionary preview |
| Settings | Anomaly threshold percentile (with test-set recall / false alarms), chunk size, preview rows, replay speed, history size, reset/clear |
| About & limitations | Team, method, rules used by the dashboard, limitations |

**Risk level** = Critical: P(attack) ≥ 0.9 and anomalous · High: P ≥ 0.9, or flagged and anomalous · Medium: flagged or anomalous · Low.
**Threat level** = share of scored flows flagged as attacks: Low < 5% · Guarded < 20% · Elevated < 50% · High ≥ 50%.

**Upload format:** the 33 raw input columns listed in the app (`proto, service, conn_state, dst_port, duration, src_bytes, …`);
`'-'` = "not applicable". Extra columns (IPs, labels) are kept in the output but never used by the models. There is **no fixed
row limit**: files are processed in chunks (10k–50k rows). The upload size limit is `server.maxUploadSize` in
`.streamlit/config.toml` (1 GB); an optional row cap can be set with the environment variable `NID_MAX_ROWS`.
The complete source file (211,043 rows) is scored in ≈16 s.

### Model versions (why 18 vs 17 missed attacks)
| Version | Where | Config | FP | FN |
|---|---|---|---|---|
| Candidate | notebook 01, report tables, threshold table, error analysis | RandomForest 150 trees, no depth limit | 38 | 18 |
| Deployed | `models/binary_model.joblib`, app, `test_predictions.csv.gz` | RandomForest 100 trees, max_depth 25 | 38 | 17 |

Both are correct for their model; `python scripts/verify_model_versions.py` re-derives every number.

### Graduation Phase-2 handover (separate deliverable)
`python scripts/build_graduation_handover.py` → `graduation_network_handover_v1/` (parquet train/validation/test with the 33 raw
inputs + labels, metadata kept separately, schema, preprocessing, quality/leakage reports, checksums). It uses the same
`src/data_prep.py` + `src/features.py` code, but a **group-aware** 70/15/15 split, and is marked **CANDIDATE**: only the
train_test subset was available, not the nine Processed Network files. Its metrics must not be compared with the AIE323 results.

## 8. Bonus features
**Smart data-mining assistant** — questions are mapped to intents (counts, model metrics, per-class recall, confusions, feature
importance, false alarms, PCA, anomaly detection, attack profiles, the user's uploaded file). Each answer is *computed* from the data /
saved results and shown with its evidence table; an optional LLM only rephrases that evidence. Out-of-scope questions are declined.
`notebooks/02_…` and `tests/test_project.py` verify the answers against independent pandas computations.

**What-If analysis** — three simulators run the deployed pipelines on modified inputs and compare original vs modified predictions
(class probabilities, P(attack), anomaly score, confusion/flag rates). Model outputs show learned associations, **not causation**.

## 9. Limitations (summary)
Single simulated test-bed (domain shift), flow-level features only, small mitm class, random rather than time-based split
(48% of AIE323 test rows have an identical model-input vector in train; measured effect on binary F1 0.9996 vs 0.9985), and
probabilities not calibrated to real-world attack rates. See the report / notebook §13 for the prioritised improvement plan.

## 10. Team
| Name | ID |
|---|---|
| Youssif Yasser Said | 22100809 |
| Aseel Muhammed Elsayed | 23101366 |
| Yehia Hassan Ahmed | 22101071 |
| Aya Nasser Mohamed | 24100509 |
| Sama Mohamed Mahmoud | 23101394 |
| Sara Ashraf Ali | 24100557 |

## References
- N. Moustafa, "A new distributed architecture for evaluating AI-based security systems at the edge: Network TON_IoT datasets," *Sustainable Cities and Society*, 2021.
- J. Han, J. Pei, H. Tong, *Data Mining: Concepts and Techniques*, 4th ed., Morgan Kaufmann.
- Pedregosa et al., "Scikit-learn: Machine Learning in Python," *JMLR*, 2011.
