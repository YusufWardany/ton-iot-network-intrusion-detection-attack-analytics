# 🛡️ IoT Network Intrusion & Cyberattack Detection

![Project cover](assets/cover.png)

![Python](https://img.shields.io/badge/Python-3.13-3776AB?logo=python&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.9.1-F7931E?logo=scikitlearn&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-app-FF4B4B?logo=streamlit&logoColor=white)

An end-to-end data-mining application that detects malicious connections in IoT network traffic, names the attack family,
flags anomalies without labels, and serves it all in an interactive Streamlit dashboard.

<!-- After deploying, paste your app link below and delete these comment marks:
🚀 **[Live app](https://YOUR-APP.streamlit.app)**
-->
🎬 **[Demo video](https://drive.google.com/file/d/1bJdXv9v-cBQhsjR4y-UuDQgLFhufhhg1/view?usp=sharing)** · 📄 **[Project report](report/Project_Report.pdf)**

## ✨ Highlights

| Binary F1 | False-alarm rate | Attack-type macro-F1 | Flows analysed |
|:---:|:---:|:---:|:---:|
| **0.9991** | **0.45%** | **0.968** | **190,474** |

- **Detection** (normal vs attack) and **classification** into 9 attack types plus normal
- **Unsupervised anomaly detection** with Isolation Forest, trained on normal traffic only
- **Leakage-aware evaluation:** IP addresses and source port are removed, even though keeping them scores higher
- **AI assistant** that answers from the real data and shows its evidence
- **What-If simulator** for flows, decision thresholds and whole batches

## 🖥️ The app

![Attack analytics dashboard](assets/app_analytics.png)

| Score traffic | Model performance |
|---|---|
| ![Scoring page](assets/app_score.png) | ![Performance page](assets/app_performance.png) |
| **What-If simulator** | **AI assistant** |
| ![What-If page](assets/app_whatif.png) | ![Assistant page](assets/app_assistant.png) |

## 🔍 Data insights

**TON_IoT network dataset** (UNSW Canberra): 211,043 Zeek connection records × 44 columns, 190,474 after removing duplicates.

![Class distribution](assets/class_distribution.png)

Each attack leaves a fingerprint in connection states and destination ports:

| Connection state by type | Destination ports by type |
|---|---|
| ![Connection states](assets/connection_states.png) | ![Ports](assets/ports.png) |

![Feature importance](assets/feature_importance.png)

## 📈 Results (held-out test set, 38,095 flows)

| Task | Model | Key metrics |
|---|---|---|
| Binary detection | Random Forest | F1 0.9991 · precision 0.9987 · recall 0.9994 |
| Attack type (10 classes) | Random Forest (tuned) | macro-F1 0.968 · accuracy 0.988 · MITM recall 0.82 |
| Baseline | Most frequent class | F1 0.876 with 100% false alarms · macro-F1 0.036 |
| Anomaly detection | Isolation Forest | ROC-AUC 0.905 · 83% recall at 10% false alarms |

![Binary evaluation](assets/binary_evaluation.png)

| Multiclass confusion matrix | Anomaly detection by type |
|---|---|
| ![Confusion matrix](assets/confusion_matrix.png) | ![Isolation Forest](assets/anomaly_detection.png) |

![PCA](assets/pca.png)

Also compared: Naïve Bayes, Logistic Regression, Decision Tree, SMOTE vs class weighting, PCA, DBSCAN and
filter / wrapper / embedded feature selection.

## ⚙️ Run locally

```bash
git clone https://github.com/YusufWardany/ton-iot-network-intrusion-detection-attack-analytics.git
cd ton-iot-network-intrusion-detection-attack-analytics
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py
```

Tests: `pip install pytest && python -m pytest -q tests/`

**Optional LLM phrasing:** add `LLM_API_KEY`, `LLM_BASE_URL` and `LLM_MODEL` to Streamlit secrets
(see `.streamlit/secrets.toml.example`). The assistant works without them.

## 🗂️ Structure

```
app.py          Streamlit dashboard
src/            features, assistant, what-if logic
models/         trained pipelines
notebooks/      full workflow and bonus verification
artifacts/      saved results and sample CSVs
data/           compressed dataset
tests/          automated tests
report/         report and screenshots
assets/         README images
```

## ⚠️ Limitations

Single simulated test-bed, flow-level features only, a small MITM class, a random (not time-based) split, and uncalibrated
probabilities. These results should not be read as real-world performance without further validation.

### Team Members

1. Youssif Yasser Said
2. Yehia Hassan Ahmed
3. Aya Nasser Mohamed
4. Sama Mohamed Mahmoud
5. Aseel Muhammed Elsayed
6. Sara Ashraf Ali

**AIE323 – Data Mining**  
Faculty of Computer Science & Engineering  
Alamein International University

*AIE323 Data Mining · Alamein International University · Faculty of Computer Science & Engineering*

## 📚 References

N. Moustafa, “A new distributed architecture for evaluating AI-based security systems at the edge: Network TON_IoT datasets,” *Sustainable Cities and Society*, 2021.
