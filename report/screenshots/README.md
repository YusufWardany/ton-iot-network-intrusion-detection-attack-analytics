<div align="center">

![IoT Network Intrusion and Cyberattack Detection](assets/cover.png)

[![Live App](https://img.shields.io/badge/Live_App-Try_it_now-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white)](https://yusufwardany-ton-iot-network-intrusion-detection-att-app-3fjv28.streamlit.app/)
[![Demo Video](https://img.shields.io/badge/Demo-Watch_video-257DE0?style=for-the-badge&logo=googledrive&logoColor=white)](https://drive.google.com/file/d/1bJdXv9v-cBQhsjR4y-UuDQgLFhufhhg1/view?usp=sharing)
[![Report](https://img.shields.io/badge/Report-Read_PDF-0B1530?style=for-the-badge)](report/Project_Report.pdf)

![Python](https://img.shields.io/badge/Python-3.13-3776AB?logo=python&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.9.1-F7931E?logo=scikitlearn&logoColor=white)

</div>

## Overview

Smart devices are easy targets for hackers. This project looks at network traffic and answers three questions:

1. **Is this connection an attack?**
2. **What kind of attack is it?** (9 types)
3. **Is it unusual**, even without knowing the attack?

The answers are served in a web app that anyone can try.

## Key results

| Attack detection (F1) | Attacks caught | False alarms | Attack type (macro-F1) |
|:---:|:---:|:---:|:---:|
| **0.999** | **99.94%** | **0.45%** | **0.968** |

*Measured on 38,095 flows the models did not train on. F1 balances caught attacks against wrong alerts. Macro-F1 gives every traffic type equal weight.*

## How it works

```mermaid
flowchart LR
    A[Network logs] --> B[Clean data] --> C[Build features]
    C --> D[Random Forest<br/>attack or normal]
    C --> E[Random Forest<br/>attack type]
    C --> F[Isolation Forest<br/>unusual traffic]
    D & E & F --> G[Streamlit app]
```

## The app

![Attack analytics dashboard](assets/app_analytics.png)
*Dashboard: traffic volume, attack types and connection behaviour at a glance.*

| Score your traffic | Compare models |
|---|---|
| ![Scoring page](assets/app_score.png) | ![Performance page](assets/app_performance.png) |
| Upload a CSV and download the predictions. | See how each model performed. |
| **What-If simulator** | **AI assistant** |
| ![What-If page](assets/app_whatif.png) | ![Assistant page](assets/app_assistant.png) |
| Change values and watch predictions move. | Ask questions and see the evidence. |

> The free app may sleep when unused. Click **“Yes, get this app back up”** and wait a moment.

## The data

We used the **TON_IoT** network dataset from UNSW Canberra: 211,043 records, or **190,474** after removing duplicates.

![Network flows per type](assets/chart_data.png)

**Takeaway:** most records are attacks, and MITM is very rare. This is why we do not rely on accuracy alone.

## Attacks leave fingerprints

![How connections end by traffic type](assets/chart_fingerprints.png)

**Takeaway:** 99% of backdoor and 82% of DoS connections are rejected. Ransomware behaves very differently (mostly mid-stream).

## Choosing the model

![F1 score and false alarms by model](assets/chart_models.png)

**Takeaway:** Random Forest gives the best balance of caught attacks and false alarms. The dummy baseline flags everything, so its F1 looks high but it is useless.

## Naming the attack

![Share of each type correctly identified](assets/chart_types.png)

**Takeaway:** most types are identified almost perfectly. **MITM** is the hardest because it has few examples.

![Top clues used by the model](assets/chart_features.png)

**Takeaway:** packet size, data volume and destination port are the strongest clues.

## Spotting unusual traffic

![Anomaly detection rate by type](assets/chart_anomaly.png)

**Takeaway:** Isolation Forest learns only from normal traffic. It catches 83% of attacks with 10% false alarms, but misses most scanning. It supports the main model and does not replace it.

## What we learned

- **Avoid data leakage.** Keeping IP addresses raised macro-F1 from 0.962 to 0.983 (cross-validation), but the model was memorising machines. We removed them.
- **Flow data has limits.** Injection and XSS are sometimes confused because the model cannot see message content.
- **The threshold is a trade-off.** Lower it to miss fewer attacks, or raise it to get fewer false alarms.

## Run it locally

```bash
git clone https://github.com/YusufWardany/ton-iot-network-intrusion-detection-attack-analytics.git
cd ton-iot-network-intrusion-detection-attack-analytics
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py
```

## Project structure

| Folder / file | Contents |
|---|---|
| `app.py` | Streamlit web app |
| `src/` | Features, AI assistant, What-If logic |
| `notebooks/` | Full analysis, step by step |
| `models/` | Trained models |
| `data/`, `artifacts/` | Dataset and saved results |
| `tests/` | Automated tests |

## Limitations

The data comes from one simulated lab, so results on real networks may be lower. The split is random, not time-based.

## Team

1. **Youssif Yasser Said**
2. Aseel Muhammed Elsayed
3. Yehia Hassan Ahmed
4. Aya Nasser Mohamed
5. Sama Mohamed Mahmoud
6. Sara Ashraf Ali

**AIE323 Data Mining** · Alamein International University · Faculty of Computer Science & Engineering

---

<sub>Dataset: N. Moustafa, “A new distributed architecture for evaluating AI-based security systems at the edge: Network TON_IoT datasets,” *Sustainable Cities and Society*, 2021.</sub>
