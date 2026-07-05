"""Kerala Flood Watch - rainfall analytics & flood-risk dashboard.

118 years of IMD rainfall data for Kerala (1901-2018), a cross-validated
flood-risk classifier, a what-if risk predictor, and live rainfall for
Kerala districts via the free Open-Meteo API.

Run locally:
    streamlit run app.py
"""

import json
from datetime import datetime

import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import requests
import streamlit as st

from utils import MONSOON_MONTHS, MONTHS, load_kerala_data

# ---------------------------------------------------------------------------
# Page setup & palette
# ---------------------------------------------------------------------------
st.set_page_config(page_title="Kerala Flood Watch", page_icon="🌧️", layout="wide")

RAIN_BLUE = "#2E86AB"   # everyday rainfall
DARK_BLUE = "#1B3B5F"   # long-term trend
FLOOD_RED = "#D1495B"   # flood years / high risk
AMBER = "#C77D2E"       # elevated risk

# District centroids for the live-rainfall page (latitude, longitude)
DISTRICTS = {
    "Kochi / Ernakulam": (9.98, 76.28),
    "Thiruvananthapuram": (8.52, 76.94),
    "Kozhikode": (11.25, 75.78),
    "Idukki": (9.91, 77.10),
    "Alappuzha": (9.49, 76.33),
    "Wayanad (Kalpetta)": (11.61, 76.08),
}


# ---------------------------------------------------------------------------
# Cached loaders (Streamlit reruns the script on every click; caching keeps
# the data load, the model load and the API call from repeating needlessly)
# ---------------------------------------------------------------------------
@st.cache_data
def get_data() -> pd.DataFrame:
    return load_kerala_data()


@st.cache_resource
def get_model():
    """Load the trained model and its metrics. Returns (None, None) if
    train_model.py has not been run yet."""
    try:
        model = joblib.load("models/flood_model.joblib")
        with open("models/metrics.json") as f:
            metrics = json.load(f)
        return model, metrics
    except FileNotFoundError:
        return None, None


@st.cache_data(ttl=1800, show_spinner=False)
def fetch_live_rainfall(lat: float, lon: float) -> dict:
    """Last 7 days + next 3 days of daily rainfall from Open-Meteo (free,
    no API key). Cached for 30 minutes per district."""
    resp = requests.get(
        "https://api.open-meteo.com/v1/forecast",
        params={
            "latitude": lat,
            "longitude": lon,
            "daily": "precipitation_sum",
            "past_days": 7,
            "forecast_days": 3,
            "timezone": "Asia/Kolkata",
        },
        timeout=10,
    )
    resp.raise_for_status()
    return resp.json()


df = get_data()
model, metrics = get_model()

# ---------------------------------------------------------------------------
# Sidebar navigation
# ---------------------------------------------------------------------------
st.sidebar.title("🌧️ Kerala Flood Watch")
page = st.sidebar.radio(
    "Go to",
    [
        "Overview",
        "Historical trends",
        "Flood-risk model",
        "Risk predictor",
        "Live rainfall",
        "About & methodology",
    ],
)
st.sidebar.markdown("---")
st.sidebar.caption(
    "IMD rainfall data for Kerala, 1901-2018. Educational project - not an "
    "official warning system. For real flood alerts follow IMD and Kerala SDMA."
)

# ===========================================================================
# PAGE 1 - OVERVIEW
# ===========================================================================
if page == "Overview":
    st.title("Kerala Flood Watch")
    st.markdown(
        "Rainfall analytics and flood-risk modelling for Kerala, built on "
        "**118 years of India Meteorological Department data (1901-2018)**."
    )

    wettest = df.loc[df["ANNUAL"].idxmax()]
    monsoon_share = df["MONSOON"].sum() / df["ANNUAL"].sum()

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Years analysed", f"{len(df)}")
    c2.metric("Average annual rainfall", f"{df['ANNUAL'].mean():,.0f} mm")
    c3.metric("Flood years", f"{int(df['FLOODS'].sum())} of {len(df)}")
    c4.metric(
        "Wettest year", f"{int(wettest['YEAR'])}", f"{wettest['ANNUAL']:,.0f} mm"
    )

    # Signature chart: 118 years of rainfall, flood years marked in red
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=df["YEAR"], y=df["ANNUAL"], mode="lines",
            name="Annual rainfall", line=dict(color=RAIN_BLUE, width=1.6),
        )
    )
    fig.add_trace(
        go.Scatter(
            x=df["YEAR"], y=df["ANNUAL"].rolling(10, center=True).mean(),
            mode="lines", name="10-year average",
            line=dict(color=DARK_BLUE, width=2.5, dash="dash"),
        )
    )
    flood_years = df[df["FLOODS"] == 1]
    fig.add_trace(
        go.Scatter(
            x=flood_years["YEAR"], y=flood_years["ANNUAL"], mode="markers",
            name="Flood year", marker=dict(color=FLOOD_RED, size=7),
        )
    )
    fig.update_layout(
        title="Annual rainfall in Kerala, 1901-2018 (flood years in red)",
        xaxis_title="Year", yaxis_title="Rainfall (mm)", height=460,
        legend=dict(orientation="h", y=1.12),
    )
    st.plotly_chart(fig, width="stretch")

    left, right = st.columns([1, 1])
    with left:
        st.subheader("Five wettest years on record")
        top5 = df.nlargest(5, "ANNUAL")[["YEAR", "ANNUAL", "MONSOON", "FLOODS"]]
        top5 = top5.rename(
            columns={
                "YEAR": "Year", "ANNUAL": "Annual (mm)",
                "MONSOON": "Jun-Sep (mm)", "FLOODS": "Flood?",
            }
        )
        top5["Flood?"] = top5["Flood?"].map({1: "Yes", 0: "No"})
        st.dataframe(top5, hide_index=True, width="stretch")
    with right:
        st.subheader("What the data says")
        st.markdown(
            f"- **{monsoon_share:.0%} of Kerala's rain falls in June-September** "
            "(the South-West monsoon), so those four months decide flood risk.\n"
            "- The two benchmark disasters - **1924 (the 'Great Flood of "
            "99', Malayalam year 1099)** and **2018** - both stand out as "
            "extreme spikes on the chart.\n"
            "- Flood years cluster wherever the blue line spikes above the "
            "dashed 10-year average - rainfall extremes, not averages, are "
            "what matter."
        )

# ===========================================================================
# PAGE 2 - HISTORICAL TRENDS
# ===========================================================================
elif page == "Historical trends":
    st.title("Historical trends")

    st.subheader("Monthly rainfall heatmap, 1901-2018")
    st.caption(
        "Each column is one year; each row is a month. The dark horizontal "
        "band across June-August is the monsoon."
    )
    matrix = df.set_index("YEAR")[MONTHS]
    heat = px.imshow(
        matrix.T, aspect="auto", color_continuous_scale="Blues",
        labels=dict(x="Year", y="Month", color="mm"),
    )
    heat.update_layout(height=420)
    st.plotly_chart(heat, width="stretch")

    left, right = st.columns(2)
    with left:
        st.subheader("Average rainfall by decade")
        decade = (
            df.assign(DECADE=(df["YEAR"] // 10) * 10)
            .groupby("DECADE")["ANNUAL"].mean().reset_index()
        )
        bar = px.bar(
            decade, x="DECADE", y="ANNUAL",
            labels={"DECADE": "Decade", "ANNUAL": "Average annual rainfall (mm)"},
            color_discrete_sequence=[RAIN_BLUE],
        )
        bar.update_layout(height=380)
        st.plotly_chart(bar, width="stretch")
    with right:
        st.subheader("Monsoon months: flood vs normal years")
        melted = df.melt(
            id_vars=["YEAR", "FLOODS"], value_vars=MONSOON_MONTHS,
            var_name="Month", value_name="Rainfall (mm)",
        )
        melted["Year type"] = np.where(
            melted["FLOODS"] == 1, "Flood year", "Normal year"
        )
        box = px.box(
            melted, x="Month", y="Rainfall (mm)", color="Year type",
            color_discrete_map={"Flood year": FLOOD_RED, "Normal year": RAIN_BLUE},
        )
        box.update_layout(height=380, legend=dict(orientation="h", y=1.15))
        st.plotly_chart(box, width="stretch")

    st.caption(
        "The box plot is the story of this project in one picture: June and "
        "July rainfall separates flood years from normal years far more "
        "cleanly than any other months."
    )
    st.download_button(
        "Download the cleaned dataset (CSV)",
        df.to_csv(index=False).encode(),
        file_name="kerala_rainfall_clean.csv",
        mime="text/csv",
    )

# ===========================================================================
# PAGE 3 - FLOOD-RISK MODEL
# ===========================================================================
elif page == "Flood-risk model":
    st.title("Flood-risk model")

    if metrics is None:
        st.error("No trained model found. Run `python train_model.py` first.")
    else:
        st.markdown(
            f"Two models were compared with **{metrics['cv_folds']}-fold "
            f"stratified cross-validation** on {metrics['n_samples']} years of "
            "data. Features: the 12 monthly rainfall totals. Target: flood "
            "year (yes/no)."
        )

        rows = []
        for model_name, res in metrics["results"].items():
            row = {"Model": model_name}
            for metric_name, v in res.items():
                pretty = metric_name.replace("_", " ").upper() \
                    if metric_name == "roc_auc" else metric_name.title()
                row[pretty] = f"{v['mean']:.3f} ± {v['std']:.3f}"
            rows.append(row)
        st.dataframe(
            pd.DataFrame(rows), hide_index=True, width="stretch"
        )
        st.success(
            f"**Winner: {metrics['best_model']}.** The simpler linear model "
            "beat the Random Forest - a classic small-data result. With only "
            "118 samples, low-variance models generalise better than "
            "flexible ones."
        )

        st.subheader("Which months drive flood risk?")
        imp = pd.DataFrame(
            {
                "Month": list(metrics["feature_importance"].keys()),
                "Importance": list(metrics["feature_importance"].values()),
            }
        )
        imp_fig = px.bar(
            imp, x="Month", y="Importance",
            color="Importance", color_continuous_scale="Blues",
        )
        imp_fig.update_layout(height=380, coloraxis_showscale=False)
        st.plotly_chart(imp_fig, width="stretch")
        st.caption(
            "Importance = normalised absolute coefficients of the logistic "
            "regression (features were standardised, so coefficients are "
            "comparable). The monsoon months dominate, which matches the "
            "physical reality of how Kerala floods happen."
        )

        with st.expander("Honest limitations (read before quoting the accuracy)"):
            st.markdown(
                "- **118 samples is small.** That is why every number above "
                "is a cross-validated mean with a standard deviation, not a "
                "single train/test split.\n"
                "- **The label is rainfall-driven.** Historical 'flood year' "
                "labels in this dataset correlate strongly with total "
                "rainfall, which makes the classification task easier than "
                "real-world flood forecasting.\n"
                "- **Floods are more than rain.** A production system would "
                "need river levels, dam storage and release data, soil "
                "saturation and urban drainage - this model sees none of "
                "that.\n"
                "- **State-level only.** Kerala floods are local; district "
                "or river-basin level data would be the next upgrade.\n"
                "- **One row needed auditing.** The community-appended 2018 "
                "value (4,473 mm annual) is well above IMD's official "
                "state-average reporting - IMD put 1 Jun-19 Aug 2018 at "
                "about 2,347 mm (42% above normal). The flood label is "
                "correct, but the magnitude should be treated with caution. "
                "A reminder to always check secondary datasets against "
                "primary sources."
            )

# ===========================================================================
# PAGE 4 - RISK PREDICTOR (what-if tool)
# ===========================================================================
elif page == "Risk predictor":
    st.title("What-if flood-risk predictor")

    if model is None or metrics is None:
        st.error("No trained model found. Run `python train_model.py` first.")
    else:
        st.markdown(
            "Set rainfall for the pre-monsoon and monsoon months and the "
            "model estimates the probability of that year being a flood "
            "year. The remaining months are held at their historical "
            "medians."
        )

        medians = metrics["monthly_median_mm"]
        scenario = st.radio(
            "Start from",
            ["A typical year (medians)", "2018 - the last great flood"],
            horizontal=True,
        )
        if scenario.startswith("2018"):
            base_row = df[df["YEAR"] == 2018].iloc[0]
            defaults = {m: int(base_row[m]) for m in MONTHS}
        else:
            defaults = {m: int(medians[m]) for m in MONTHS}

        slider_months = ["MAY", "JUN", "JUL", "AUG", "SEP"]
        cols = st.columns(len(slider_months))
        user_input = {}
        for i, m in enumerate(slider_months):
            with cols[i]:
                # The key includes the scenario so switching scenario
                # resets the sliders to the new defaults.
                user_input[m] = st.slider(
                    m.title(), min_value=0, max_value=1500,
                    value=min(defaults[m], 1500), step=10,
                    key=f"{m}_{scenario}",
                )

        feature_vector = np.array(
            [[user_input.get(m, medians[m]) for m in MONTHS]]
        )
        prob = float(model.predict_proba(feature_vector)[0][1])

        left, right = st.columns([1, 1])
        with left:
            gauge = go.Figure(
                go.Indicator(
                    mode="gauge+number",
                    value=prob * 100,
                    number={"suffix": "%"},
                    title={"text": "Flood-year probability"},
                    gauge={
                        "axis": {"range": [0, 100]},
                        "bar": {"color": DARK_BLUE},
                        "steps": [
                            {"range": [0, 35], "color": "#DDEBF5"},
                            {"range": [35, 65], "color": "#F9E4B7"},
                            {"range": [65, 100], "color": "#F5C6CB"},
                        ],
                    },
                )
            )
            gauge.update_layout(height=330, margin=dict(t=60, b=10))
            st.plotly_chart(gauge, width="stretch")
        with right:
            if prob >= 0.65:
                st.error(
                    f"**High risk ({prob:.0%}).** Rainfall at these levels has "
                    "historically meant a flood year for Kerala."
                )
            elif prob >= 0.35:
                st.warning(
                    f"**Borderline ({prob:.0%}).** This is the grey zone - "
                    "small changes in June/July rainfall tip the outcome."
                )
            else:
                st.info(
                    f"**Low risk ({prob:.0%}).** Rainfall at these levels "
                    "looks like a normal year."
                )

            compare = pd.DataFrame(
                {
                    "Month": slider_months,
                    "Your input": [user_input[m] for m in slider_months],
                    "Historical median": [medians[m] for m in slider_months],
                }
            ).melt(id_vars="Month", var_name="Series", value_name="mm")
            cmp_fig = px.bar(
                compare, x="Month", y="mm", color="Series", barmode="group",
                color_discrete_map={
                    "Your input": FLOOD_RED, "Historical median": RAIN_BLUE
                },
            )
            cmp_fig.update_layout(height=300, legend=dict(orientation="h", y=1.2))
            st.plotly_chart(cmp_fig, width="stretch")

        st.caption(
            "A what-if simulator on historical patterns - not a forecast of "
            "any specific future year."
        )

# ===========================================================================
# PAGE 5 - LIVE RAINFALL
# ===========================================================================
elif page == "Live rainfall":
    st.title("Live rainfall - Kerala districts")
    st.markdown(
        "Daily rainfall for the last 7 days plus a 3-day forecast, fetched "
        "live from the free **Open-Meteo** API, and compared against the "
        "1901-2018 average for the current month."
    )

    district = st.selectbox("District", list(DISTRICTS.keys()))
    lat, lon = DISTRICTS[district]

    try:
        payload = fetch_live_rainfall(lat, lon)
        daily = payload["daily"]
        rain = pd.DataFrame(
            {"Date": daily["time"], "Rain (mm)": daily["precipitation_sum"]}
        )
        rain["Rain (mm)"] = rain["Rain (mm)"].fillna(0)
        today = datetime.now().strftime("%Y-%m-%d")
        rain["Kind"] = np.where(
            rain["Date"] < today, "Observed", "Today & forecast"
        )

        week_total = rain.loc[rain["Kind"] == "Observed", "Rain (mm)"].sum()
        month_name = datetime.now().strftime("%B")
        month_col = MONTHS[datetime.now().month - 1]
        typical_week = df[month_col].mean() / 4.33  # avg weeks per month

        ratio = (week_total / typical_week) if typical_week > 0 else 0.0
        if ratio >= 2.5:
            status_text, status_color = "Well above normal", FLOOD_RED
        elif ratio >= 1.5:
            status_text, status_color = "Above normal", AMBER
        else:
            status_text, status_color = "Near or below normal", RAIN_BLUE

        c1, c2, c3 = st.columns(3)
        c1.metric("Rain, last 7 days", f"{week_total:.0f} mm")
        c2.metric(f"Typical week in {month_name}", f"{typical_week:.0f} mm")
        c3.metric("Current vs typical", f"{ratio:.1f}×")
        st.markdown(
            f"<h4>Status: <span style='color:{status_color}'>{status_text}"
            f"</span></h4>",
            unsafe_allow_html=True,
        )

        bar = px.bar(
            rain, x="Date", y="Rain (mm)", color="Kind",
            color_discrete_map={
                "Observed": RAIN_BLUE, "Today & forecast": "#A8C6DA"
            },
        )
        bar.update_layout(height=380, legend=dict(orientation="h", y=1.15))
        st.plotly_chart(bar, width="stretch")

        st.caption(
            "The comparison against the 1901-2018 monthly average is a "
            "simple heuristic indicator, not an official warning. For real "
            "alerts follow IMD and the Kerala State Disaster Management "
            "Authority."
        )
    except Exception:
        st.warning(
            "Live weather is unavailable right now - the Open-Meteo API "
            "could not be reached from this machine. Everything else in the "
            "dashboard works offline; try this page again once the app has "
            "internet access."
        )

# ===========================================================================
# PAGE 6 - ABOUT & METHODOLOGY
# ===========================================================================
else:
    st.title("About & methodology")
    st.markdown(
        """
**Kerala Flood Watch** is an end-to-end data-science portfolio project:
data cleaning → exploratory analysis → model comparison with
cross-validation → an interactive app, deployed on Streamlit Cloud.

#### Data
- **Historical:** monthly rainfall for Kerala, 1901-2018, originally from
  the India Meteorological Department (IMD), via the public *Kerala Floods*
  dataset (widely mirrored on Kaggle/GitHub). 118 years, 60 labelled flood
  years.
- **Live:** the free [Open-Meteo](https://open-meteo.com) forecast API
  (no API key required).
- **Data-quality note:** while auditing the file I found the
  community-appended 2018 row (4,473 mm annual) is substantially higher
  than IMD's official state-average figures for 2018 (~2,347 mm for
  1 Jun-19 Aug, 42% above normal). The flood *label* is correct; the
  magnitude is kept as-is but flagged here and in the model limitations.

#### Method
1. Cleaned the raw file (stray spaces in headers, YES/NO labels → 1/0) in
   one shared module (`utils.py`) so the app and the training script can
   never disagree.
2. Compared Logistic Regression and Random Forest with 5-fold stratified
   cross-validation - honest evaluation for a 118-row dataset.
3. Refit the winner on the full history and shipped it inside this app,
   with feature importances and limitations stated openly.

#### Limitations
This is an educational project. Real flood forecasting needs river gauge
data, dam storage/release records, soil saturation and much finer spatial
resolution. Do not use this app for safety decisions - follow IMD and the
Kerala State Disaster Management Authority (KSDMA).

#### Author
**Nidhun Krishna VP** - B.Sc. Data Science, Kristu Jayanti College
(2023-2026). LinkedIn:
[nidhun-vp-9a6942368](https://www.linkedin.com/in/nidhun-vp-9a6942368)

Built as an AI-assisted pair-programming project with Claude (Anthropic):
the analysis plan, modelling decisions and code were developed together,
and every step is documented in the README.
        """
    )
