# 🛡️ IoT Network Intrusion Detection

Detect cyberattacks in IoT network traffic with machine learning, and explore the results in an interactive dashboard.

[![Open in Streamlit](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://yusufwardany-ton-iot-network-intrusion-detection-att-app-3fjv28.streamlit.app/)
[![tests](https://github.com/YusufWardany/ton-iot-network-intrusion-detection-attack-analytics/actions/workflows/tests.yml/badge.svg)](https://github.com/YusufWardany/ton-iot-network-intrusion-detection-attack-analytics/actions/workflows/tests.yml)
![Python](https://img.shields.io/badge/python-3.13-blue)
![Streamlit](https://img.shields.io/badge/streamlit-1.68-ff4b4b)

## 🚀 Try it live
**👉 [https://yusufwardany-ton-iot-network-intrusion-detection-att-app-3fjv28.streamlit.app](https://yusufwardany-ton-iot-network-intrusion-detection-att-app-3fjv28.streamlit.app/)**

No install needed. Open the link, then try *Live traffic replay*, *Score traffic* or the *What-If simulator*.
_The app sleeps when nobody uses it. If you see a "wake up" button, click it and wait a minute._

## What it does
- **Finds attacks:** is a network connection normal or an attack?
- **Names the attack:** scanning, DDoS, DoS, injection, password, backdoor, XSS, ransomware or MITM.
- **Spots unusual traffic:** finds anomalies without using labels.
- **Explains why:** shows why a flow was flagged.
- **Bonus:** an AI assistant and a What-If simulator.

## Results
Tested on 38,095 flows the models had never seen.

| Task | Model | Result |
|---|---|---|
| Attack vs normal | Random Forest | F1 **0.999**, recall 99.9%, false alarms **0.45%** |
| Attack type (10 classes) | Random Forest | macro-F1 **0.97** |
| Unusual traffic | Isolation Forest | ROC-AUC **0.905** |

## Dashboard
<table>
  <tr>
    <td width="50%" valign="top">
      <img src="docs/screenshots/01-overview.png" alt="Overview"><br>
      <b>Overview</b><br>Threat level, key numbers and traffic timeline.
    </td>
    <td width="50%" valign="top">
      <img src="docs/screenshots/02-live-replay.png" alt="Live traffic replay"><br>
      <b>Live traffic replay</b><br>Real traffic scored by the models in real time.
    </td>
  </tr>
  <tr>
    <td width="50%" valign="top">
      <img src="docs/screenshots/03-score-traffic.png" alt="Score your own file"><br>
      <b>Score your own file</b><br>Upload a CSV and get risk levels and attack types.
    </td>
    <td width="50%" valign="top">
      <img src="docs/screenshots/04-alert-center.png" alt="Alert center"><br>
      <b>Alert center</b><br>Critical alerts, ready to review and export.
    </td>
  </tr>
  <tr>
    <td width="50%" valign="top">
      <img src="docs/screenshots/07-whatif.png" alt="What-If simulator"><br>
      <b>What-If simulator</b><br>Change a flow and see how the prediction changes.
    </td>
    <td width="50%" valign="top">
      <img src="docs/screenshots/08-ai-assistant.png" alt="AI assistant"><br>
      <b>AI assistant</b><br>Ask questions about the data and models.
    </td>
  </tr>
</table>

The app has 13 pages. [Open the demo](https://yusufwardany-ton-iot-network-intrusion-detection-att-app-3fjv28.streamlit.app/) to try them all.

## Data
[TON_IoT](https://research.unsw.edu.au/projects/toniot-datasets) network dataset (UNSW Canberra): 211,043 connections, 190,474 after removing duplicates.

Ready-to-use files in [`data/`](data/):
- `train_test_network.csv.gz`: the original data
- `cleaned_network_dataset.csv`: cleaned data, 190,474 flows
- `engineered_network_features.csv`: the 48 model features (33 raw + 15 engineered) with labels

## Built with
Python · scikit-learn · pandas · Streamlit · Plotly · pytest · GitHub Actions

## Run it locally
```bash
git clone https://github.com/YusufWardany/ton-iot-network-intrusion-detection-attack-analytics.git
cd ton-iot-network-intrusion-detection-attack-analytics
pip install -r requirements.txt
streamlit run app.py
```

On Windows you can also double-click `run_app.bat` (it expects a `.venv` folder next to it).

## Learn more
- 📄 [Project report](report/Project_Report.pdf)
- 📚 [Full technical documentation](docs/DETAILS.md)

## Team
AIE323 Data Mining, Project 4 · Alamein International University

Aseel Muhammed Elsayed · Yehia Hassan Ahmed · Aya Nasser Mohamed · Sama Mohamed Mahmoud · Youssif Yasser Said · Sara Ashraf Ali
