<div align="center">

# 🛡️ IoT Network Intrusion Detection

**Machine learning that spots cyberattacks in IoT network traffic,<br>with an interactive dashboard to explore every result.**

<a href="https://yusufwardany-ton-iot-network-intrusion-detection-att-app-3fjv28.streamlit.app/"><img src="https://img.shields.io/badge/%E2%96%B6%20LIVE%20DEMO-Open%20the%20app-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white" alt="Live demo"></a>

<a href="https://github.com/YusufWardany/ton-iot-network-intrusion-detection-attack-analytics/actions/workflows/tests.yml"><img src="https://github.com/YusufWardany/ton-iot-network-intrusion-detection-attack-analytics/actions/workflows/tests.yml/badge.svg" alt="tests"></a>
<img src="https://img.shields.io/badge/python-3.13-3776AB?logo=python&logoColor=white" alt="Python 3.13">
<img src="https://img.shields.io/badge/scikit--learn-Random%20Forest%20%2B%20Isolation%20Forest-F7931E?logo=scikitlearn&logoColor=white" alt="scikit-learn">
<img src="https://img.shields.io/badge/dashboard-Streamlit-FF4B4B?logo=streamlit&logoColor=white" alt="Streamlit">

<br>

<img src="docs/readme/hero.png" alt="Dashboard overview" width="92%">

</div>

<br>

## ✨ Highlights

<div align="center">

<table>
  <tr>
    <td align="center"><h3>0.999</h3></td>
    <td align="center"><h3>99.9%</h3></td>
    <td align="center"><h3>0.45%</h3></td>
    <td align="center"><h3>0.97</h3></td>
    <td align="center"><h3>0.905</h3></td>
  </tr>
  <tr>
    <td align="center"><sub>F1 score<br>attack vs normal</sub></td>
    <td align="center"><sub>attack<br>recall</sub></td>
    <td align="center"><sub>false<br>alarms</sub></td>
    <td align="center"><sub>macro-F1<br>10 attack types</sub></td>
    <td align="center"><sub>ROC-AUC<br>unusual traffic</sub></td>
  </tr>
</table>

<sub>Measured on 38,095 flows the models never saw during training.</sub>

</div>

## 🔍 What it does

- **Finds attacks:** is a network connection normal or an attack?
- **Names the attack:** scanning, DDoS, DoS, injection, password, backdoor, XSS, ransomware or MITM.
- **Spots unusual traffic:** finds anomalies without using any labels.
- **Explains its decisions:** shows why a flow was flagged.
- **Bonus tools:** an AI assistant and a What-If simulator.

## 🧠 How it works

```mermaid
flowchart LR
    A["TON_IoT traffic<br/>211,043 flows"] --> B["Clean data +<br/>48 features"]
    B --> C["Random Forest<br/>attack or normal?"]
    B --> D["Random Forest<br/>which attack type?"]
    B --> E["Isolation Forest<br/>unusual traffic?"]
    C --> F["Streamlit<br/>dashboard"]
    D --> F
    E --> F
```

## 📸 Dashboard tour

<div align="center">

<table>
  <tr>
    <td width="50%" valign="top" align="center">
      <b>Live traffic replay</b><br>
      <sub>Real flows scored by the models as they stream in</sub><br><br>
      <img src="docs/readme/live-replay.png" alt="Live traffic replay" width="100%">
      <br><br>
    </td>
    <td width="50%" valign="top" align="center">
      <b>Score your own file</b><br>
      <sub>Upload a CSV and get risk levels and attack types</sub><br><br>
      <img src="docs/readme/score.png" alt="Score your own file" width="100%">
      <br><br>
    </td>
  </tr>
  <tr>
    <td width="50%" valign="top" align="center">
      <b>Alert center</b><br>
      <sub>Critical alerts to review, acknowledge and export</sub><br><br>
      <img src="docs/readme/alerts.png" alt="Alert center" width="100%">
      <br><br>
    </td>
    <td width="50%" valign="top" align="center">
      <b>What-If simulator</b><br>
      <sub>Change a flow and watch the prediction change</sub><br><br>
      <img src="docs/readme/whatif.png" alt="What-If simulator" width="100%">
      <br><br>
    </td>
  </tr>
  <tr>
    <td width="50%" valign="top" align="center">
      <b>AI assistant</b><br>
      <sub>Ask questions about the data and models, with evidence</sub><br><br>
      <img src="docs/readme/assistant.png" alt="AI assistant" width="100%">
      <br><br>
    </td>
    <td width="50%" valign="top" align="center">
      <b>Anomaly detection</b><br>
      <sub>Recall vs false alarms for every threshold</sub><br><br>
      <img src="docs/readme/anomaly.png" alt="Anomaly detection" width="100%">
      <br><br>
    </td>
  </tr>
</table>

</div>

<details>
<summary><b>More screens</b> (anomaly detection, classifier, EDA, model performance)</summary>
<br>
<div align="center">

<table>
  <tr>
    <td width="50%" valign="top" align="center">
      <b>Overview</b><br>
      <sub>Threat level, key numbers and the traffic timeline</sub><br><br>
      <img src="docs/readme/overview.png" alt="Overview" width="100%">
      <br><br>
    </td>
    <td width="50%" valign="top" align="center">
      <b>Attack-type classifier</b><br>
      <sub>Per-class results and confusion matrix</sub><br><br>
      <img src="docs/readme/classifier.png" alt="Attack-type classifier" width="100%">
      <br><br>
    </td>
  </tr>
  <tr>
    <td width="50%" valign="top" align="center">
      <b>EDA &amp; features</b><br>
      <sub>Data quality and the 12 EDA figure groups</sub><br><br>
      <img src="docs/readme/eda.png" alt="EDA &amp; features" width="100%">
      <br><br>
    </td>
    <td width="50%" valign="top" align="center">
      <b>Model performance</b><br>
      <sub>All candidate models side by side</sub><br><br>
      <img src="docs/readme/performance.png" alt="Model performance" width="100%">
      <br><br>
    </td>
  </tr>
</table>

</div>

</details>

The app has 13 pages in total. **[Open the live demo](https://yusufwardany-ton-iot-network-intrusion-detection-att-app-3fjv28.streamlit.app/)** to try them all.

> The app sleeps when nobody is using it. If you see a "wake up" button, click it and wait about a minute.

## ⚡ Quick start

```bash
git clone https://github.com/YusufWardany/ton-iot-network-intrusion-detection-attack-analytics.git
cd ton-iot-network-intrusion-detection-attack-analytics
pip install -r requirements.txt
streamlit run app.py
```

On Windows you can also double-click `run_app.bat` (it expects a `.venv` folder next to it).

## 📊 Data

[TON_IoT](https://research.unsw.edu.au/projects/toniot-datasets) network dataset (UNSW Canberra): 211,043 connections, 190,474 after removing duplicates.

| File in [`data/`](data/) | What it is |
|---|---|
| `train_test_network.csv.gz` | The original data |
| `cleaned_network_dataset.csv` | Cleaned data, 190,474 flows |
| `engineered_network_features.csv` | The 48 model features (33 raw + 15 engineered) with labels |

## 🧰 Built with

Python · scikit-learn · pandas · Streamlit · Plotly · pytest · GitHub Actions

## 📚 More

- 📄 [Project report (PDF)](report/Project_Report.pdf)
- 📖 [Full technical documentation](docs/DETAILS.md)

## 👥 Team
| Name | ID |
|---|---|
| Youssif Yasser Said | 22100809 |
| Aseel Muhammed Elsayed | 23101366 |
| Yehia Hassan Ahmed | 22101071 |
| Aya Nasser Mohamed | 24100509 |
| Sama Mohamed Mahmoud | 23101394 |
| Sara Ashraf Ali | 24100557 |
