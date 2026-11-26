# 🛡️ ToN-IoT Network Intrusion Detection & Attack Analytics

A Data Mining project that uses machine learning to detect network attacks, classify malicious traffic, and analyze network activity through an interactive dashboard.

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.x-blue?logo=python" />
  <img src="https://img.shields.io/badge/Machine%20Learning-Scikit--learn-orange" />
  <img src="https://img.shields.io/badge/Dashboard-Streamlit-red?logo=streamlit" />
  <img src="https://img.shields.io/badge/Status-In%20Progress-yellow" />
</p>

---

## 🎯 Project Overview

Using the **ToN-IoT Network Traffic Dataset**, this project aims to:

- Analyze normal and malicious network traffic.
- Detect attacks using machine learning.
- Classify different attack categories.
- Explore anomalies and important network features.
- Present insights through a Streamlit dashboard.

## 🔄 Project Workflow

```mermaid
flowchart TD
    A[ToN-IoT Dataset] --> B[Data Exploration]
    B --> C[Data Preprocessing]
    C --> D[Feature Selection & PCA]
    D --> E[Machine Learning]
    E --> F[Model Evaluation]
    F --> G[Streamlit Dashboard]
    G --> H[Traffic Analysis & Prediction]
```

## 🧠 Main Tasks

| Member | Assigned Work |
|---|---|
| 01 | Dataset Understanding & EDA |
| 02 | Data Cleaning & Preprocessing |
| 03 | Binary Classification |
| 04 | Multiclass Classification |
| 05 | PCA, Feature Selection & Anomaly Detection |
| 06 | Model Integration & Dashboard |

Each member has a dedicated folder containing `TASK.md` and a `work` directory for their deliverables.

## 📊 Dashboard Preview

*Screenshots will be added after implementation.*

### Dashboard Overview
![Dashboard Overview](images/dashboard-overview.png)

### Traffic Analysis
![Traffic Analysis](images/traffic-analysis.png)

### Attack Analytics
![Attack Analytics](images/attack-analytics.png)

### Model Performance
![Model Performance](images/model-performance.png)

### Prediction Results
![Prediction Results](images/prediction-results.png)

## 🛠️ Technologies

- Python
- Pandas & NumPy
- Scikit-learn
- Matplotlib & Seaborn
- Streamlit
- Jupyter Notebook
- Git & GitHub

## 📁 Repository Structure

```text
├── members/
│   ├── member-01-dataset-eda/
│   ├── member-02-data-preprocessing/
│   ├── member-03-binary-classification/
│   ├── member-04-multiclass-classification/
│   ├── member-05-advanced-analysis/
│   └── member-06-dashboard-integration/
├── images/              # Project screenshots
├── data/                # Dataset (not committed)
├── notebooks/
├── src/
├── models/
├── dashboard/
├── reports/
├── requirements.txt
└── README.md
```

## 📚 Dataset

**ToN-IoT Network Traffic Dataset**

Official source: [UNSW Canberra Cyber](https://research.unsw.edu.au/projects/toniot-datasets)

## 👥 Team

**Data Mining Project – Team Members**

See the [`members`](members/) directory for individual responsibilities and contributions.

---

<p align="center">
  <b>Built with Python, Machine Learning & Streamlit</b><br/>
  <sub>Academic Data Mining Project</sub>
</p>
