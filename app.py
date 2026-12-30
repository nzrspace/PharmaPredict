
"""
PharmaPredict — Online Pharmacy Demand Dashboard

Run:
    streamlit run app.py

Required:
    data_utils.py
    artifacts_final/
"""

import html
import io
import json
import calendar
from datetime import timedelta
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st

from data_utils import (
    TARGET,
    REQUIRED,
    TEMPLATE_CSV,
    evaluate,
    prepare_upload
)

# =====================================================
# CONFIGURATION
# =====================================================

ART = Path("artifacts_final")
DEMAND_ART = Path("artifacts_demand_v2")

PINE = "#073B35"
DEEP = "#052E2B"
TEAL = "#12877B"
MINT = "#BDEBDD"
AMBER = "#F0A33B"
INK = "#E7F6F1"
MUTED = "#9ABDB4"
LEAF = "#43B581"
BG = "#041F1D"
PANEL = "#082F2B"
BORDER = "#15574F"

st.set_page_config(
    page_title="PharmaPredict | Online Pharmacy Demand Dashboard",
    page_icon="💊",
    layout="wide",
    initial_sidebar_state="collapsed"
)

# =====================================================
# ORIGINAL DASHBOARD DESIGN
# =====================================================

CSS = f"""
<style>
@import url(
'https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Sora:wght@600;700&display=swap'
);

html, body, .stApp,
[data-testid="stMarkdownContainer"],
label, button, input {{
    font-family:'DM Sans','Segoe UI',sans-serif;
}}

.stApp {{
    background:{BG};
    color:{INK};
}}

.block-container {{
    padding-top:.8rem;
    padding-bottom:2rem;
    max-width:1500px;
}}

#MainMenu, footer,
[data-testid="stSidebar"],
[data-testid="collapsedControl"],
[data-testid="stAppDeployButton"] {{
    display:none;
}}

[data-testid="stHeader"] {{
    background:transparent;
}}

h1,h2,h3,h4 {{
    font-family:'Sora','Segoe UI',sans-serif;
    color:#DDF7EE;
}}

h3 {{
    font-size:1.12rem;
}}

p,label,
[data-testid="stMarkdownContainer"] {{
    color:{INK};
}}

/* ORIGINAL HEADER */

.st-key-main_header {{
    background:linear-gradient(
        110deg,{DEEP} 0%,{PINE} 58%,#07594F 100%
    );
    border:1px solid {BORDER};
    border-radius:20px;
    padding:16px 20px 13px;
    margin-bottom:16px;
    box-shadow:0 8px 24px rgba(0,0,0,.16);
}}

.st-key-main_header
[data-testid="stHorizontalBlock"] {{
    gap:12px;
    align-items:center;
}}

.st-key-main_header
[data-testid="column"] {{
    min-width:0;
}}

.st-key-main_header
[data-testid="stVerticalBlock"] {{
    gap:8px;
}}

.hero {{
    display:flex;
    align-items:center;
    gap:14px;
    min-height:64px;
}}

.hero-left {{
    display:flex;
    align-items:center;
    gap:14px;
    min-width:0;
}}

.hero-logo {{
    width:52px;
    height:52px;
    flex:none;
    display:grid;
    place-items:center;
    border-radius:50%;
    background:#F6FFFC;
}}

.hero-title {{
    font-family:'Sora',sans-serif;
    font-size:1.65rem;
    font-weight:700;
    line-height:1.2;
    color:#FFFFFF;
}}

.hero-title span {{
    color:#54DCC1;
}}

.hero-sub {{
    color:#A9DCD0;
    font-size:.88rem;
    margin-top:4px;
}}

.hero-art {{
    flex:none;
}}

/* ORIGINAL NAVIGATION */

.st-key-main_header
div[data-testid="stRadio"] {{
    margin:0;
}}

.st-key-main_header
div[data-testid="stRadio"] > label {{
    display:none;
}}

.st-key-main_header
div[data-testid="stRadio"]
> div[role="radiogroup"] {{
    gap:6px;
    flex-wrap:wrap;
    align-items:center;
    justify-content:center;
}}

.st-key-main_header
div[data-testid="stRadio"]
> div[role="radiogroup"] label {{
    background:#073D38;
    border:1px solid #176A60;
    border-radius:12px;
    padding:8px 11px;
    color:#DDF7EE !important;
    margin:0;
    min-height:38px;
}}

.st-key-main_header
div[data-testid="stRadio"]
> div[role="radiogroup"] label:hover {{
    background:#10574F;
    border-color:#3CCDB1;
}}

.st-key-main_header
div[data-testid="stRadio"]
> div[role="radiogroup"]
label:has(input:checked) {{
    background:{TEAL};
    border-color:#65E4CB;
    box-shadow:0 0 0 1px #65E4CB inset;
}}

.st-key-main_header
div[data-testid="stRadio"]
> div[role="radiogroup"] label p {{
    color:#DDF7EE !important;
    font-size:.82rem;
    font-weight:700;
    white-space:nowrap;
}}

/* PANELS */

[data-testid="stVerticalBlockBorderWrapper"] {{
    background:{PANEL};
    border:1px solid {BORDER};
    border-radius:14px;
}}

[data-testid="stMetric"] {{
    background:{PANEL};
    border:1px solid {BORDER};
    border-radius:12px;
    padding:14px 16px;
}}

[data-testid="stMetricLabel"] p {{
    color:{MUTED} !important;
}}

[data-testid="stMetricValue"] {{
    color:#E9FFF7 !important;
}}

[data-baseweb="select"] > div,
[data-baseweb="input"] > div {{
    background:#062824 !important;
    border-color:#1C6A5E !important;
    color:#E7F6F1 !important;
}}

.stButton > button,
.stDownloadButton > button {{
    background:{TEAL};
    color:white;
    border:1px solid #2CB49F;
    border-radius:10px;
    font-weight:700;
}}

.stButton > button:hover,
.stDownloadButton > button:hover {{
    background:#159B8B;
    color:white;
    border-color:#58DCC2;
}}

[data-testid="stDataFrame"] {{
    border:1px solid {BORDER};
    border-radius:10px;
}}

/* KPI CARDS */

.kpi {{
    background:{PANEL};
    border:1px solid {BORDER};
    border-left:6px solid {TEAL};
    border-radius:8px 14px 14px 8px;
    padding:14px 16px;
    min-height:100px;
}}

.kpi.k2 {{
    border-left-color:{LEAF};
}}

.kpi.k3 {{
    border-left-color:#19B8A0;
}}

.kpi.k4 {{
    border-left-color:{AMBER};
}}

.kpi .lb {{
    font-size:.85rem;
    color:{MUTED};
    font-weight:600;
}}

.kpi .vl {{
    font-family:'Sora',sans-serif;
    font-size:1.55rem;
    font-weight:700;
    color:#F0FFF9;
}}

.kpi .nt {{
    font-size:.78rem;
    color:{MUTED};
}}

/* PREDICTION RESULT */

.result {{
    background:linear-gradient(130deg,{PINE},{TEAL});
    border:1px solid #258D7D;
    color:white;
    border-radius:16px;
    padding:22px;
}}

.result .rl {{
    color:#C8F2E5;
    font-size:.92rem;
}}

.result .rv {{
    font-family:'Sora',sans-serif;
    font-size:2.8rem;
    font-weight:700;
    line-height:1.3;
    color:white;
}}

.result .rn {{
    color:#D8F8EF;
    font-size:.9rem;
    margin-top:6px;
}}

.empty {{
    border:2px dashed #24695E;
    border-radius:16px;
    padding:24px;
    color:{MUTED};
    background:{PANEL};
}}

.foot {{
    color:{MUTED};
    font-size:.82rem;
    text-align:center;
    margin-top:28px;
}}

@media(max-width:1100px) {{
    .hero-art {{display:none;}}
    .hero-title {{font-size:1.35rem;}}
}}

@media(max-width:750px) {{
    .st-key-main_header {{padding:12px;}}
    .hero-title {{font-size:1.2rem;}}
    .hero-logo {{width:42px;height:42px;}}
}}

/* Upload CSV button */
[data-testid="stFileUploader"] button {{
    background-color: #12807C !important;
    color: #FFFFFF !important;
    border: 1px solid #12807C !important;
    font-weight: 600 !important;
}}

/* Upload button text and icon */
[data-testid="stFileUploader"] button * {{
    color: #FFFFFF !important;
}}

/* Upload button hover */
[data-testid="stFileUploader"] button:hover {{
    background-color: #0B4F4A !important;
    border-color: #0B4F4A !important;
}}

</style>
"""

st.markdown(CSS, unsafe_allow_html=True)

# =====================================================
# ORIGINAL HEADER LOGO
# =====================================================

HEADER_LEFT = f"""
<div class="hero-left">
  <div class="hero-logo">
    <svg width="31" height="31" viewBox="0 0 34 34">
      <rect x="12" y="3" width="10" height="28"
            rx="3" fill="{LEAF}"/>
      <rect x="3" y="12" width="28" height="10"
            rx="3" fill="{TEAL}"/>
    </svg>
  </div>
  <div>
    <div class="hero-title">
      Pharma<span>Predict</span>
    </div>
    <div class="hero-sub">
      Explore order patterns and predict demand
      for drugs and supplies.
    </div>
  </div>
</div>
"""

HEADER_ART = f"""
<svg class="hero-art" width="115" height="56"
     viewBox="0 0 115 56">
  <g transform="rotate(-25 28 27)">
    <rect x="2" y="16" width="54" height="22"
          rx="11" fill="#F5FFFC"/>
    <path d="M29 16h16a11 11 0 0 1 0 22H29z"
          fill="{AMBER}"/>
  </g>
  <g transform="rotate(22 77 27)">
    <rect x="53" y="16" width="54" height="22"
          rx="11" fill="#BDEBDD"/>
    <path d="M80 16h16a11 11 0 0 1 0 22H80z"
          fill="{LEAF}"/>
  </g>
</svg>
"""

# =====================================================
# HELPER FUNCTIONS
# =====================================================

def tidy(fig, height=360, legend=False):
    fig.update_layout(
        title_font=dict(color=INK, size=17),
        height=height,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(
            family="DM Sans, sans-serif",
            color=INK
        ),
        margin=dict(l=8, r=8, t=42, b=8),
        colorway=[
            "#19B8A0", AMBER, LEAF,
            "#8BDCC8", "#5BC0BE"
        ],
        showlegend=legend,
        legend=dict(
            orientation="h",
            y=1.12,
            x=0,
            title=None
        )
    )
    fig.update_xaxes(
        gridcolor="#17473F",
        zeroline=False
    )
    fig.update_yaxes(
        gridcolor="#17473F",
        zeroline=False
    )
    return fig


def kpi(label, value, note="", cls="k1"):
    return (
        f'<div class="kpi {cls}">'
        f'<div class="lb">{html.escape(label)}</div>'
        f'<div class="vl">{html.escape(str(value))}</div>'
        f'<div class="nt">{html.escape(note)}</div>'
        '</div>'
    )


@st.cache_resource
def load_model():
    return joblib.load(ART / "rf_model.joblib")



@st.cache_data
def load_default():

    # Load the cleaned v3 historical dataset
    clean = pd.read_csv(
        "pharmacy_cleaned_v3.csv",
        parse_dates=["addeddate"]
    )

    # Remove known invalid placeholder product names
    invalid_names = {
        "c%2-a",
        "xxxxxxxxx",
        "xxxxxxxxxxx"
    }

    clean = clean[
        ~clean["name"].astype(str).str.strip().str.lower().isin(
            invalid_names
        )
    ].copy()

    # Keep the previous model's test predictions available
    # for existing uploaded-data functionality
    pred = pd.read_csv(
        ART / "test_predictions.csv.gz",
        parse_dates=["addeddate"]
    )

    imp = pd.read_csv(
        ART / "feature_importance.csv"
    )

    with open(
        ART / "metrics.json",
        encoding="utf-8"
    ) as file:
        metrics = json.load(file)

    return clean, pred, imp, metrics


@st.cache_data(show_spinner="Processing uploaded data...")
def process_upload(file_bytes):
    try:
        raw = pd.read_csv(io.BytesIO(file_bytes))
    except UnicodeDecodeError:
        raw = pd.read_csv(
            io.BytesIO(file_bytes),
            encoding="latin-1"
        )

    bundle = load_model()

    df, info = prepare_upload(
        raw, bundle["encoders"]
    )

    df["predicted"] = bundle["model"].predict(
        df[bundle["features"]]
    )

    info["metrics"] = (
        evaluate(df[TARGET], df["predicted"])
        if info["has_actual"] else None
    )

    return df, info


@st.cache_resource
def load_demand_model():
    path = DEMAND_ART / "daily_demand_model.joblib"
    if not path.exists():
        raise FileNotFoundError(
            f"Daily demand model not found: {path}"
        )
    return joblib.load(path)

@st.cache_data
def load_demand_metrics():
    with open(DEMAND_ART / "metrics.json", encoding="utf-8") as file:
        return json.load(file)



def demand_features(history, date, product_id):
    values = np.asarray(history, dtype=float)

    def lag(n):
        return float(values[-n]) if len(values) >= n else 0.0

    def avg(n):
        return float(values[-n:].mean()) if len(values) else 0.0

    def count(n):
        return int(np.count_nonzero(values[-n:]))

    sold = np.flatnonzero(values > 0)

    days_since_sale = (
        len(values) - sold[-1]
        if len(sold)
        else 365
    )

    return [
        product_id,
        date.weekday(),
        date.month,
        date.day,
        lag(1),
        lag(7),
        lag(14),
        lag(28),
        avg(7),
        avg(14),
        avg(28),
        count(7),
        count(28),
        min(int(days_since_sale), 365)
    ]


def forecast_product_demand(bundle, product, start, end):
    model = bundle["model"]
    product_id = bundle["product_ids"][product]
    history = list(map(float, bundle["history"][product]))

    last_date = pd.Timestamp(bundle["last_date"]).normalize()
    start = pd.Timestamp(start).normalize()
    end = pd.Timestamp(end).normalize()

    if start <= last_date:
        raise ValueError(
            f"Choose a period after {last_date.date()}."
        )

    dates = pd.date_range(
        last_date + pd.Timedelta(days=1),
        end,
        freq="D"
    )

    predictions = []

    for date in dates:
        row = pd.DataFrame(
            [demand_features(history, date, product_id)],
            columns=bundle["features"]
        )

        value = max(0.0, float(model.predict(row)[0]))
        history.append(value)
        predictions.append(value)

    result = pd.DataFrame({
        "date": dates,
        "predicted_units": predictions
    })

    selected = result[result["date"] >= start].copy()

    return float(selected["predicted_units"].sum())


# =====================================================
# LOAD MODEL
# =====================================================

if not (ART / "rf_model.joblib").exists():
    st.error(
        "Trained model not found. "
        "Check the artifacts_final folder."
    )
    st.stop()

bundle = load_model()

default_clean, default_pred, imp, metrics = load_default()

# =====================================================
# ORIGINAL HEADER AND NAVIGATION
# =====================================================

with st.container(key="main_header"):

    with st.container():
        brand_col, art_col = st.columns(
            [1, .18],
            vertical_alignment="center",
            gap="small"
        )

        with brand_col:
            st.markdown(
                f'<div class="hero">{HEADER_LEFT}</div>',
                unsafe_allow_html=True
            )

        with art_col:
            st.markdown(
                HEADER_ART,
                unsafe_allow_html=True
            )

    with st.container():
        page = st.radio(
            "Choose a dashboard page",
            [
                "📊 Overview",
                "📈 Demand trends",
                "💊 Products",
                "🔮 Predict",
                "🧠 Model insights"
            ],
            horizontal=True,
            label_visibility="collapsed",
            key="top_navigation"
        )

# =====================================================
# DATA SOURCE AND FILTERS
# =====================================================

with st.container(border=True):
    c1, c2, c3 = st.columns(
        [1.5, 1.1, 1.1],
        gap="large"
    )

    with c1:
        st.markdown("**Data source**")

        source = st.radio(
            "Data source",
            [
                "Project dataset",
                "Upload my own dataset"
            ],
            horizontal=True,
            label_visibility="collapsed"
        )

        if source == "Project dataset":
            clean = default_clean
            pred = default_pred
            has_actual = True
            info = None

        else:
            uploaded = st.file_uploader(
                "Upload CSV",
                type=["csv"]
            )

            with st.expander(
                "What should my file look like?"
            ):
                st.write("Required columns:", REQUIRED)

                st.write(
                    "Optional columns: Invoice, Sales_Sheet"
                )

                st.download_button(
                    "Download CSV template",
                    TEMPLATE_CSV,
                    "template.csv",
                    "text/csv"
                )

            if uploaded is None:
                st.info(
                    "Upload a CSV file to continue."
                )
                st.stop()

            try:
                clean, info = process_upload(
                    uploaded.getvalue()
                )
            except Exception as error:
                st.error(str(error))
                st.stop()

            pred = clean
            has_actual = info["has_actual"]

    dmin = clean["addeddate"].min().date()
    dmax = clean["addeddate"].max().date()

    with c2:
        st.markdown("**Date range**")

        date_range = st.date_input(
            "Date range",
            (dmin, dmax),
            min_value=dmin,
            max_value=dmax,
            label_visibility="collapsed"
        )

    with c3:
        st.markdown("**Product type**")

        all_types = sorted(
            clean["type"].dropna().unique()
        )

        types = st.multiselect(
            "Product type",
            all_types,
            default=all_types,
            label_visibility="collapsed"
        )

if not isinstance(date_range, (tuple, list)) or len(date_range) != 2:
    st.info("Select a start date and end date.")
    st.stop()

start_filter = pd.Timestamp(date_range[0])
end_filter = pd.Timestamp(date_range[1])

f = clean[
    clean["addeddate"].between(
        start_filter, end_filter + pd.Timedelta(days=1), inclusive="left"
    ) &
    clean["type"].isin(types)
]

fp = pred[
    pred["addeddate"].between(
        start_filter, end_filter + pd.Timedelta(days=1), inclusive="left"
    ) &
    pred["type"].isin(types)
]

if f.empty:
    st.warning(
        "No data matches the selected filters."
    )
    st.stop()

value_col = TARGET if has_actual else "predicted"
value_label = "sold" if has_actual else "predicted"

# =====================================================
# KPI CARDS
# =====================================================

k1, k2, k3, k4 = st.columns(4, gap="medium")

if "Invoice" in f.columns:
    k1.markdown(
        kpi(
            "Orders",
            f"{f['Invoice'].nunique():,}",
            "separate invoices"
        ),
        unsafe_allow_html=True
    )
else:
    k1.markdown(
        kpi(
            "Order lines",
            f"{len(f):,}",
            "transaction records"
        ),
        unsafe_allow_html=True
    )

k2.markdown(
    kpi(
        f"Units {value_label}",
        f"{f[value_col].sum():,.0f}",
        "drugs and supplies",
        "k2"
    ),
    unsafe_allow_html=True
)

k3.markdown(
    kpi(
        "Different products",
        f"{f['name'].nunique():,}",
        "unique product names",
        "k3"
    ),
    unsafe_allow_html=True
)

if source == "Project dataset":
    k4.markdown(
        kpi(
            "Daily forecast RMSE",
            f'{load_demand_metrics()["daily"]["RMSE"]:.2f}',
            "units per product-day",
            "k4"
        ),
        unsafe_allow_html=True
    )

elif info["metrics"]:
    k4.markdown(
        kpi(
            "Model error (RMSE)",
            f"{info['metrics']['RMSE']:.2f}",
            "uploaded data",
            "k4"
        ),
        unsafe_allow_html=True
    )

else:
    k4.markdown(
        kpi(
            "Order lines",
            f"{len(f):,}",
            "uploaded data",
            "k4"
        ),
        unsafe_allow_html=True
    )

st.write("")

# =====================================================
# TAB 1: OVERVIEW
# =====================================================

if page == "📊 Overview":

    left, right = st.columns(
        [1.6, 1], gap="large"
    )

    with left:
        st.markdown(
            f"### Top 10 products by units {value_label}"
        )

        top = (
            f.groupby("name")[value_col]
            .sum()
            .nlargest(10)
            .reset_index()
        )

        fig = px.bar(
            top,
            x=value_col,
            y="name",
            orientation="h",
            labels={
                value_col: "Units",
                "name": ""
            }
        )

        fig.update_traces(
            marker_color="#19B8A0"
        )
        fig.update_yaxes(
            autorange="reversed"
        )

        st.plotly_chart(
            tidy(fig, 430),
            use_container_width=True
        )

    
    with right:
        st.markdown("### How accurate is the model?")

        if source == "Project dataset":

            demand_metrics = load_demand_metrics()

            comparison = pd.DataFrame([
                {
                    "Frequency": "Daily",
                    "MAE": demand_metrics["daily"]["MAE"],
                    "RMSE": demand_metrics["daily"]["RMSE"],
                    "R²": demand_metrics["daily"]["R2"],
                    "WAPE (%)": demand_metrics["daily"]["WAPE_%"]
                },
                {
                    "Frequency": "Weekly",
                    "MAE": demand_metrics["weekly"]["MAE"],
                    "RMSE": demand_metrics["weekly"]["RMSE"],
                    "R²": demand_metrics["weekly"]["R2"],
                    "WAPE (%)": demand_metrics["weekly"]["WAPE_%"]
                },
                {
                    "Frequency": "Monthly",
                    "MAE": demand_metrics["monthly"]["MAE"],
                    "RMSE": demand_metrics["monthly"]["RMSE"],
                    "R²": demand_metrics["monthly"]["R2"],
                    "WAPE (%)": demand_metrics["monthly"]["WAPE_%"]
                }
            ])

            st.dataframe(
                comparison.round(3),
                use_container_width=True,
                hide_index=True
            )

            st.caption(
                "Performance of the Random Forest "
                "daily-demand forecasting model."
            )

        elif info["metrics"]:

            st.caption(
                "Uploaded dataset evaluation "
                "(previous order-line model)."
            )

            st.dataframe(
                pd.DataFrame({
                    "Uploaded data": info["metrics"]
                }).round(3),
                use_container_width=True
            )

        else:

            st.info(
                "Actual sales values are required "
                "to calculate model accuracy."
            )

        with st.expander("How to read this dashboard"):

            st.write(
                "MAE and RMSE measure prediction errors "
                "in units. Lower values are better. "
                "R² measures explained variation. "
                "WAPE measures total absolute error "
                "relative to total actual demand."
            )


    st.markdown("### Quick demand snapshots")

    a, b, c = st.columns(3, gap="medium")

    with a:
        monthly = (
            f.set_index("addeddate")[value_col]
            .resample("MS")
            .sum()
            .reset_index()
        )

        fig = px.line(
            monthly,
            x="addeddate",
            y=value_col,
            title="Monthly demand"
        )
        
        fig.update_xaxes(
            tickformat="%b %Y"
        )

        st.plotly_chart(
            tidy(fig, 300),
            use_container_width=True
        )

    with b:
        by_type = (
            f.groupby("type")[value_col]
            .sum()
            .reset_index()
        )

        fig = px.pie(
            by_type,
            names="type",
            values=value_col,
            hole=.58,
            title="Drug and supply mix"
        )

        fig = tidy(fig, 330, True)

        fig.update_layout(
            legend=dict(
                font=dict(
                    color="#FFFFFF",
                    size=13
                ),
                orientation="h",
                yanchor="bottom",
                y=1.02,
                xanchor="left",
                x=0
            ),
            margin=dict(t=90, b=10, l=10, r=10)
        )

        st.plotly_chart(
            fig,
            use_container_width=True
        )


    with c:
        forms = (
            f.groupby("dosage_form")[value_col]
            .sum()
            .nlargest(7)
            .reset_index()
        )

        fig = px.bar(
            forms,
            x=value_col,
            y="dosage_form",
            orientation="h",
            title="Top dosage forms"
        )

        fig.update_yaxes(
            autorange="reversed"
        )

        st.plotly_chart(
            tidy(fig, 300),
            use_container_width=True
        )

# =====================================================
# TAB 2: DEMAND TRENDS
# =====================================================

elif page == "📈 Demand trends":

    st.markdown("### Historical Demand Over Time")

    st.caption(
        "Explore actual online pharmacy sales trends "
        "by day, week, or month."
    )

    frequency = st.radio(
        "Group by",
        ["Daily", "Weekly", "Monthly"],
        horizontal=True
    )

    rule = {
        "Daily": "D",
        "Weekly": "W-SUN",
        "Monthly": "MS"
    }[frequency]

    if has_actual:

        trend = (
            f.set_index("addeddate")[TARGET]
            .resample(rule)
            .sum()
            .reset_index()
        )

        # Exclude incomplete final week
        if frequency == "Weekly":
            trend = trend[
                trend["addeddate"] <= f["addeddate"].max().normalize()
            ]

        fig = px.line(
            trend,
            x="addeddate",
            y=TARGET,
            markers=True,
            labels={
                "addeddate": "Date",
                TARGET: "Units sold"
            },
            title=f"{frequency} Historical Demand"
        )

        fig.update_traces(
            line_color="#19B8A0"
        )

        st.plotly_chart(
            tidy(fig, 500),
            use_container_width=True
        )

        st.caption(
            "This chart shows actual units sold "
            "from historical transaction records. "
            "For future demand forecasts, "
            "use the Predict page."
        )

        if frequency == "Weekly":
            st.caption(
                "Incomplete final weeks are excluded "
                "to ensure consistent weekly comparisons."
            )

    else:

        st.info(
            "Historical demand trends require "
            "actual Sales_Sheet values in the dataset."
        )
# =====================================================
# TAB 3: PRODUCTS
# =====================================================


elif page == "💊 Products":

    st.markdown("### Product Demand Analysis")

    st.caption(
        "Explore historical sales of drugs and supplies "
        "based on actual transaction records."
    )

    if has_actual:

        c1, c2 = st.columns(2, gap="large")

        with c1:

            st.markdown("### Drug or supply?")

            by_type = (
                f.groupby("type")[TARGET]
                .sum()
                .reset_index()
            )

            fig = px.bar(
                by_type,
                x="type",
                y=TARGET,
                color="type",
                labels={
                    "type": "Product type",
                    TARGET: "Units sold"
                }
            )

            fig_monthly.update_layout(
                font=dict(color="#FFFFFF"),
                xaxis=dict(
                    tickfont=dict(color="#FFFFFF"),
                    title_font=dict(color="#FFFFFF")
                 ),
                 yaxis=dict(
                     tickfont=dict(color="#FFFFFF"),
                     title_font=dict(color="#FFFFFF")
                ) ,
                legend=dict(font=dict(color="#FFFFFF"))
            )

            st.plotly_chart(
                tidy(fig, 350),
                use_container_width=True
            )

        with c2:

            st.markdown("### Top dosage forms")

            by_form = (
                f.groupby("dosage_form")[TARGET]
                .sum()
                .nlargest(10)
                .reset_index()
            )

            fig = px.bar(
                by_form,
                x="dosage_form",
                y=TARGET,
                labels={
                    "dosage_form": "Dosage form",
                    TARGET: "Units sold"
                }
            )

            fig_monthly.update_layout(
                font=dict(color="#FFFFFF"),
                xaxis=dict(
                    tickfont=dict(color="#FFFFFF"),
                    title_font=dict(color="#FFFFFF")
                ),
                yaxis=dict(
                    tickfont=dict(color="#FFFFFF"),
                    title_font=dict(color="#FFFFFF")
                ),
                legend=dict(font=dict(color="#FFFFFF"))
            )

            st.plotly_chart(
                tidy(fig, 350),
                use_container_width=True
            )

        st.markdown("### Top 15 Products by Units Sold")

        by_product = (
            f.groupby("name")[TARGET]
            .sum()
            .nlargest(15)
            .reset_index()
        )

        fig = px.bar(
            by_product,
            x=TARGET,
            y="name",
            orientation="h",
            labels={
                TARGET: "Units sold",
                "name": "Product"
            }
        )

        fig.update_traces(
            marker_color="#19B8A0"
        )

        fig.update_yaxes(
            autorange="reversed"
        )

        fig_monthly.update_layout(
                font=dict(color="#FFFFFF"),
                xaxis=dict(
                    tickfont=dict(color="#FFFFFF"),
                    title_font=dict(color="#FFFFFF")
                ),
                yaxis=dict(
                    tickfont=dict(color="#FFFFFF"),
                    title_font=dict(color="#FFFFFF")
                ),
                    legend=dict(font=dict(color="#FFFFFF"))
        )

        st.plotly_chart(
            tidy(fig, 450),
            use_container_width=True
        )

        st.caption(
            "These charts display historical units sold, "
            "not future demand predictions. "
            "Use the Predict page for forecasting."
        )

    else:

        st.info(
            "Historical product demand analysis requires "
            "actual Sales_Sheet values in the uploaded dataset."
        )

# =====================================================
# TAB 4: DAILY / WEEKLY / MONTHLY DEMAND FORECAST
# =====================================================

elif page == "🔮 Predict":

    st.markdown("### Predict Product Demand")
    st.caption(
        "Forecast total medicine demand for a selected "
        "day, week, or month using Random Forest."
    )

    try:
        demand_bundle = load_demand_model()
    except Exception as error:
        st.error(str(error))
        st.stop()

    products = sorted(demand_bundle["product_ids"].keys())

    last_date = pd.Timestamp(
        demand_bundle["last_date"]
    ).date()

    # Limit forecasts to the first 90 days after
    # the last historical observation.
    max_date = (
        pd.Timestamp(last_date) +
        pd.Timedelta(days=90)
    ).date()

    first_date = (
        pd.Timestamp(last_date) +
        pd.Timedelta(days=1)
    ).date()

    left, right = st.columns(
        [1.1, 1],
        gap="large"
    )

    with left:

        name = st.selectbox(
            "Product name",
            products,
            key="demand_product"
        )

        frequency = st.radio(
            "Prediction frequency",
            ["Daily", "Weekly", "Monthly"],
            horizontal=True,
            key="demand_frequency"
        )

        if frequency == "Daily":

            selected_date = st.date_input(
                "Select date",
                value=first_date,
                min_value=first_date,
                max_value=max_date,
                key="forecast_daily_date"
            )

            start = selected_date
            end = selected_date

        elif frequency == "Weekly":

            selected_date = st.date_input(
                "Select week (Monday to Sunday)",
                value=first_date + timedelta(
                    days=(7 - first_date.weekday()) % 7
                    ),
                min_value=first_date,
                max_value=max_date,
                key="forecast_week_date"
            )

            start = (
                selected_date -
                timedelta(days=selected_date.weekday())
            )

            end = start + timedelta(days=6)

            st.caption(
                f"Selected week: {start} to {end}"
            )

        else:

            available_months = pd.period_range(
                start=pd.Timestamp(first_date).to_period("M"),
                end=pd.Timestamp(max_date).to_period("M"),
                freq="M"
            )

            selected_month = st.selectbox(
                "Select month",
                available_months,
                format_func=lambda p: p.strftime("%B %Y"),
                key="forecast_month"
            )

            start = selected_month.start_time.date()
            end = selected_month.end_time.date()

        selection = (
            name,
            frequency,
            str(start),
            str(end)
        )

        valid_period = (
            start >= first_date and
            end <= max_date
        )

        if not valid_period:
            st.warning(
                "The selected period must fall entirely "
                "within the supported forecast window: "
                f"{first_date} to {max_date}."
            )

        if st.button(
            "Predict Demand",
            type="primary",
            use_container_width=True,
            disabled=not valid_period
        ):

            with st.spinner("Forecasting demand..."):

                try:
                    estimated_total = forecast_product_demand(
                        demand_bundle,
                        name,
                        start,
                        end
                    )

                    estimated_units = max(
                        0,
                        round(estimated_total)
                    )

                    st.session_state["demand_prediction"] = {
                        "selection": selection,
                        "name": name,
                        "frequency": frequency,
                        "total": estimated_units,
                        "raw_total": estimated_total,
                        "start": str(start),
                        "end": str(end)
                    }

                except Exception as error:
                    st.error(f"Prediction failed: {error}")

    with right:

        st.markdown("### Prediction Result")

        result = st.session_state.get(
            "demand_prediction"
        )

        if (
            result is not None and
            result.get("selection") != selection
        ):
            result = None

        if result is None:

            st.markdown(
                '<div class="empty">'
                'Select a medicine and prediction period, '
                'then click <b>Predict Demand</b>.'
                '</div>',
                unsafe_allow_html=True
            )

        else:

            st.markdown(
                f'<div class="result">'
                f'<div class="rl">'
                f'Estimated {html.escape(result["frequency"])} Demand'
                f'</div>'
                f'<div class="rv">'
                f'{result["total"]:,} units'
                f'</div>'
                f'<div class="rn">'
                f'{html.escape(result["name"])}'
                f'</div>'
                '</div>',
                unsafe_allow_html=True
            )

            st.caption(
                f'Forecast period: {result["start"]} '
                f'to {result["end"]}'
            )

            st.caption(
                "Forecast generated using Random Forest "
                "and historical daily product demand. "
                "This is an estimate, not guaranteed sales."
            )

    st.caption(
        f"Historical data ends: {last_date}. "
        "Forecasts are restricted to the following "
        "90 days because longer-range predictions "
        "have not been validated."
    )


# =====================================================
# TAB 5: MODEL INSIGHTS
# =====================================================


elif page == "🧠 Model insights":

    st.markdown("### Daily Demand Forecasting Model")

    st.caption(
        "Model performance and feature importance "
        "for the Random Forest daily-demand forecasting model."
    )

    # Load the NEW daily-demand model and its metrics
    try:
        demand_bundle = load_demand_model()
        demand_metrics = load_demand_metrics()

    except Exception as error:
        st.error(f"Unable to load demand model: {error}")
        st.stop()

    # ================================================
    # 1. MODEL PERFORMANCE
    # ================================================

    st.markdown("### Model Performance")

    performance = pd.DataFrame([
        {
            "Frequency": "Daily",
            "MAE": demand_metrics["daily"]["MAE"],
            "RMSE": demand_metrics["daily"]["RMSE"],
            "R²": demand_metrics["daily"]["R2"],
            "WAPE (%)": demand_metrics["daily"]["WAPE_%"]
        },
        {
            "Frequency": "Weekly",
            "MAE": demand_metrics["weekly"]["MAE"],
            "RMSE": demand_metrics["weekly"]["RMSE"],
            "R²": demand_metrics["weekly"]["R2"],
            "WAPE (%)": demand_metrics["weekly"]["WAPE_%"]
        },
        {
            "Frequency": "Monthly",
            "MAE": demand_metrics["monthly"]["MAE"],
            "RMSE": demand_metrics["monthly"]["RMSE"],
            "R²": demand_metrics["monthly"]["R2"],
            "WAPE (%)": demand_metrics["monthly"]["WAPE_%"]
        }
    ])

    st.dataframe(
        performance.round(3),
        use_container_width=True,
        hide_index=True
    )

    st.caption(
        "Daily, weekly, and monthly metrics evaluate "
        "different aggregation periods. "
        "Lower MAE, RMSE, and WAPE are better. "
        "Higher R² is better."
    )

    # ================================================
    # 2. PERFORMANCE CHARTS
    # ================================================

    c1, c2 = st.columns(2, gap="large")

    with c1:

        fig = px.bar(
            performance,
            x="Frequency",
            y="R²",
            title="Model Performance (R²)"
        )

        fig.update_traces(
            marker_color="#19B8A0"
        )

        fig_monthly.update_layout(
            font=dict(color="#FFFFFF"),
            xaxis=dict(
                tickfont=dict(color="#FFFFFF"),
                title_font=dict(color="#FFFFFF")
            ),
            yaxis=dict(
                tickfont=dict(color="#FFFFFF"),
                title_font=dict(color="#FFFFFF")
            ),
            legend=dict(font=dict(color="#FFFFFF"))
        )

        st.plotly_chart(
            tidy(fig, 350),
            use_container_width=True
        )

    with c2:

        fig = px.bar(
            performance,
            x="Frequency",
            y="WAPE (%)",
            title="Forecast Error (WAPE)"
        )

        fig.update_traces(
            marker_color=LEAF
        )

        fig_monthly.update_layout(
            font=dict(color="#FFFFFF"),
            xaxis=dict(
                tickfont=dict(color="#FFFFFF"),
                title_font=dict(color="#FFFFFF")
            ),
            yaxis=dict(
                tickfont=dict(color="#FFFFFF"),
                title_font=dict(color="#FFFFFF")
            ),
            legend=dict(font=dict(color="#FFFFFF"))
        )

        st.plotly_chart(
            tidy(fig, 350),
            use_container_width=True
        )

    # ================================================
    # 3. FEATURE IMPORTANCE
    # ================================================

    st.markdown("### Feature Importance")

    model = demand_bundle["model"]
    features = demand_bundle["features"]

    importance_df = pd.DataFrame({
        "Feature": features,
        "MDI": model.feature_importances_
    }).sort_values("MDI")

    fig = px.bar(
        importance_df,
        x="MDI",
        y="Feature",
        orientation="h",
        title="Feature Importance (MDI)"
    )

    fig.update_traces(
        marker_color="#19B8A0"
    )

    fig_monthly.update_layout(
        font=dict(color="#FFFFFF"),
        xaxis=dict(
            tickfont=dict(color="#FFFFFF"),
            title_font=dict(color="#FFFFFF")
        ),
        yaxis=dict(
            tickfont=dict(color="#FFFFFF"),
            title_font=dict(color="#FFFFFF")
        ),
        legend=dict(font=dict(color="#FFFFFF"))
    )

    st.plotly_chart(
        tidy(fig, 430),
        use_container_width=True
    )

    st.caption(
        "MDI (Mean Decrease in Impurity) shows "
        "how much each feature contributes to "
        "the Random Forest's tree splits. "
        "Higher importance indicates greater "
        "influence within the model, not causation."
    )

    # ================================================
    # 4. FEATURE EXPLANATIONS
    # ================================================

    st.markdown("### Understanding the Features")

    
    feature_explanations = pd.DataFrame({
        "Feature": [
            "product_id",
            "dow",
            "month",
            "day",
            "lag1",
            "lag7",
            "lag14",
            "lag28",
            "roll7",
            "roll14",
            "roll28",
            "nonzero7",
            "nonzero28",
            "days_since_sale"
        ],
        "Meaning": [
            "Encoded product name",
            "Day of the week",
            "Month of the year",
            "Day of the month",
            "Units sold 1 day earlier",
            "Units sold 7 days earlier",
            "Units sold 14 days earlier",
            "Units sold 28 days earlier",
            "Average daily units over the previous 7 days",
            "Average daily units over the previous 14 days",
            "Average daily units over the previous 28 days",
            "Number of days with sales in the previous 7 days",
            "Number of days with sales in the previous 28 days",
            "Number of days since the most recent sale"
        ]
    })

    st.dataframe(
        feature_explanations,
        use_container_width=True,
        hide_index=True
    )

    # ================================================
    # 5. MODEL LIMITATIONS
    # ================================================

    st.markdown("### Model Limitations")

    st.info(
        "The model forecasts demand using historical "
        "product sales and time-related features. "
        "It does not use current inventory levels, "
        "supplier information, or future promotions."
    )

    st.warning(
        "Forecasting accuracy is limited, especially "
        "for products with irregular or low demand. "
        "Predictions should support planning decisions "
        "rather than be treated as guaranteed demand."
    )

# =====================================================
# FOOTER
# =====================================================

st.markdown(
    '<div class="foot">'
    'PharmaPredict · Online Pharmacy Demand Dashboard'
    '</div>',
    unsafe_allow_html=True
)
