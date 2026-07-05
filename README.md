# 🌧️ Kerala Flood Watch

**Rainfall analytics and flood-risk prediction for Kerala, India** — built on 118 years
of India Meteorological Department data (1901–2018), a cross-validated machine-learning
classifier, and live rainfall from the Open-Meteo API, all inside an interactive
Streamlit dashboard.

> **Live demo:** _add your Streamlit Cloud link here after deploying (see below)_

![Python](https://img.shields.io/badge/Python-3.10+-blue)
![Streamlit](https://img.shields.io/badge/Streamlit-app-FF4B4B)
![scikit--learn](https://img.shields.io/badge/scikit--learn-ML-orange)
![License](https://img.shields.io/badge/License-MIT-green)

---

## Why this project

The 2018 floods were the worst Kerala had seen since the "Great Flood of 99" in 1924 —
over 480 lives lost and around a million people displaced. As a data-science student
from Kerala, I wanted to answer a simple question with real data: **how well does
rainfall alone predict a flood year, and which months matter most?**

This is an end-to-end project: raw data → cleaning → exploratory analysis →
model comparison with honest cross-validation → an interactive, deployed app.

## What the dashboard does

| Page | What you get |
|---|---|
| **Overview** | 118-year rainfall timeline with every flood year marked, headline statistics |
| **Historical trends** | Year × month rainfall heatmap, decade averages, flood-vs-normal box plots |
| **Flood-risk model** | Cross-validated comparison of two models, feature importances, honest limitations |
| **Risk predictor** | What-if tool: set monsoon rainfall with sliders, get a flood probability gauge (try the "2018" preset) |
| **Live rainfall** | Last 7 days + 3-day forecast for six Kerala districts via Open-Meteo, compared against the 118-year normal |
| **About & methodology** | Data sources, method, limitations, author |

## Screenshots

_Add 2–3 screenshots here after running the app (the Overview chart, the risk
gauge, and the heatmap look best). On Windows: Win+Shift+S to snip, then drag the
images into this file on GitHub._

## Key findings

1. **69.3% of Kerala's annual rain falls in June–September** — the South-West
   monsoon effectively decides flood risk on its own.
2. **June and July rainfall separate flood years from normal years** more cleanly
   than any other months (see the box plot on the Historical Trends page), and the
   model's feature importances agree.
3. **The simple model won.** Logistic Regression beat Random Forest across every
   metric. With only 118 samples, a low-variance linear model generalises better
   than a flexible ensemble — a classic small-data lesson.
4. **The data needed auditing.** The community-appended 2018 row (4,473 mm) is well
   above IMD's official state-average reporting for 2018 (~2,347 mm for
   1 Jun–19 Aug, 42% above normal). The flood label is correct; the magnitude is
   flagged in the app rather than silently trusted.

## Model card

Evaluated with **5-fold stratified cross-validation** on 118 years
(60 flood / 58 normal). Features: the 12 monthly rainfall totals.
Target: flood year (yes/no). Values are mean ± standard deviation across folds.

| Metric | Logistic Regression ✅ | Random Forest |
|---|---|---|
| Accuracy | **0.949 ± 0.033** | 0.813 ± 0.060 |
| Precision | **0.968 ± 0.039** | 0.845 ± 0.092 |
| Recall | **0.933 ± 0.062** | 0.800 ± 0.135 |
| F1 | **0.948 ± 0.033** | 0.809 ± 0.065 |
| ROC-AUC | **0.996 ± 0.006** | 0.906 ± 0.042 |

The winning model is refitted on the full dataset and committed to
`models/flood_model.joblib`, so the app works immediately after cloning.

**Why the scores are this high (be honest about it):** the historical flood
labels in this dataset correlate strongly with total rainfall, which makes the
classification task easier than real-world flood forecasting. Real forecasting
needs river levels, dam storage/release data and soil saturation — see
*Limitations*.

## Project structure

```
kerala-flood-watch/
├── app.py               # Streamlit dashboard (6 pages)
├── train_model.py       # training pipeline: CV comparison → save best model
├── utils.py             # shared data loading & cleaning (single source of truth)
├── data/
│   └── kerala_rainfall.csv    # IMD monthly rainfall, Kerala, 1901–2018
├── models/
│   ├── flood_model.joblib     # trained model (committed for easy deploy)
│   └── metrics.json           # CV scores, importances, historical medians
├── requirements.txt
├── LICENSE
└── README.md
```

## Run it locally

```bash
# 1. Get the code (clone, or download the ZIP and extract)
cd kerala-flood-watch

# 2. Install dependencies
pip install -r requirements.txt

# 3. (Optional) retrain the model — a trained copy is already committed
python train_model.py

# 4. Launch the dashboard
streamlit run app.py
```

## Deploy free on Streamlit Community Cloud

1. Create a **public GitHub repository** (e.g. `kerala-flood-watch`) and upload
   everything in this folder. No git commands needed — on GitHub use
   *Add file → Upload files* and drag the files in (upload the `data/` and
   `models/` folders too).
2. Go to **share.streamlit.io**, sign in with GitHub, click **Create app**.
3. Pick your repository, branch `main`, main file **`app.py`** → **Deploy**.
4. In 2–3 minutes you get a public URL. Paste it at the top of this README, on
   your CV, and on LinkedIn.

## Data

- **Historical rainfall:** India Meteorological Department (IMD) monthly data for
  the Kerala subdivision, 1901–2018, via the widely used public *Kerala Floods*
  dataset (mirrored on Kaggle and GitHub; this copy from the
  [amandp13/Flood-Prediction-Model](https://github.com/amandp13/Flood-Prediction-Model)
  mirror).
- **Live rainfall:** [Open-Meteo](https://open-meteo.com) free forecast API — no
  API key required, which keeps the deployed app zero-cost.
- **2018 flood facts** cross-checked against the Central Water Commission's
  *Kerala Floods of August 2018* study report.

## Limitations

This is an educational portfolio project, **not** a flood-warning system.

- 118 samples is a small dataset; every metric is therefore reported as a
  cross-validated mean ± std, never a single train/test split.
- Flood-year labels correlate strongly with rainfall totals, making the task
  easier than operational forecasting.
- Real floods also depend on dam storage and releases, river levels, soil
  saturation and drainage — none of which this model sees. The 2018 disaster in
  particular involved reservoir management, not rainfall alone.
- State-level data hides local variation; Kerala's floods are local events.

For real alerts, follow the **India Meteorological Department (IMD)** and the
**Kerala State Disaster Management Authority (KSDMA)**.

## Roadmap

- District-level rainfall and river-basin analysis (Periyar first)
- KSEB dam storage/release data as additional model features
- A Power BI version of the dashboard
- An annotated Jupyter notebook version of the analysis

## Author

**Nidhun Krishna VP** — B.Sc. Data Science, Kristu Jayanti College (2023–2026),
from Kerala, India.
LinkedIn: [nidhun-vp-9a6942368](https://www.linkedin.com/in/nidhun-vp-9a6942368)

Built as an **AI-assisted pair-programming project with Claude (Anthropic)**:
the analysis plan, modelling decisions, data audit and code were developed
collaboratively, and every design choice is documented in this README and inside
the app itself.

Licensed under the [MIT License](LICENSE).
