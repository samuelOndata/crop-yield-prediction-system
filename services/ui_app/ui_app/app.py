"""
app.py – AgriYield AI Streamlit UI

Fix included:
- Random sample actual yield is sent to the FastAPI /predict endpoint as `actual`.
- PostgreSQL `predictions.actual` will no longer be NULL for untouched random samples.
- Manual predictions still send actual=None.
- Prediction page only; dashboard navigation removed from this file.
"""

import math
from pathlib import Path

import pandas as pd
import requests
import streamlit as st


# ─────────────────────────────────────────────
# Config
# ─────────────────────────────────────────────

API_BASE = "http://inference_api:8000"
TEST_DATA_PATH = Path("/app/data_storage/dataset_test.parquet")

st.set_page_config(
    page_title="AgriYield AI",
    page_icon="🌾",
    layout="wide",
    initial_sidebar_state="expanded",
)


# ─────────────────────────────────────────────
# CSS
# ─────────────────────────────────────────────

st.markdown(
    """
<style>
@import url('https://fonts.googleapis.com/css2?family=Sora:wght@300;400;500;600;700&family=JetBrains+Mono:wght@400;500;600&display=swap');

:root {
    --bg:         #1A1208;
    --bg2:        #211608;
    --surface:    #2C1E0A;
    --surface2:   #3A2810;
    --border:     #4A3418;
    --border-dk:  #5C4220;
    --green:      #5EA832;
    --green-dk:   #4A8A22;
    --green-lt:   #7EC85A;
    --text:       #F0E8D8;
    --text-sm:    #D4C8A8;
    --muted:      #A89060;
    --hint:       #7A6040;
    --orange:     #E07820;
    --orange-lt:  #F09840;
    --brown:      #8B5E2A;
    --red:        #C04040;
    --metric-bg:  #2A1C08;
    --input-bg:   #211608;
}

html, body, [class*="css"] {
    font-family: 'Sora', sans-serif;
    background-color: var(--bg);
    color: var(--text);
    font-size: 15px;
}

#MainMenu, footer, header { visibility: hidden; }
.block-container { padding: 2rem 2.5rem 3rem; max-width: 1180px; }

section[data-testid="stSidebar"] {
    background: var(--bg2);
    border-right: 2px solid var(--border-dk);
}
section[data-testid="stSidebar"] * { color: var(--text) !important; }

.hero {
    background: linear-gradient(135deg, var(--surface2) 0%, var(--surface) 60%, #1A1208 100%);
    border: 1px solid var(--border-dk);
    border-radius: 10px;
    padding: 2rem 2.4rem 1.8rem;
    margin-bottom: 2rem;
    position: relative;
    overflow: hidden;
}
.hero::before {
    content: "🌾";
    position: absolute;
    right: 2rem;
    top: 50%;
    transform: translateY(-50%);
    font-size: 4.5rem;
    opacity: .18;
}
.hero h1 {
    font-size: 2rem;
    font-weight: 700;
    color: var(--text);
    margin: 0 0 .3rem;
    letter-spacing: -.03em;
    line-height: 1.1;
}
.hero h1 span { color: var(--orange); }
.hero p {
    color: var(--text-sm);
    font-size: .92rem;
    margin: 0;
    font-weight: 300;
}
.hero .badge {
    display: inline-block;
    background: var(--green);
    color: #0A1A04;
    font-size: .65rem;
    font-weight: 700;
    letter-spacing: .1em;
    text-transform: uppercase;
    padding: .18rem .55rem;
    border-radius: 3px;
    margin-bottom: .6rem;
}

.page-title {
    margin-bottom: 1.6rem;
    padding-bottom: 1rem;
    border-bottom: 1px solid var(--border-dk);
}
.page-title h1 {
    font-size: 1.4rem;
    font-weight: 600;
    color: var(--text);
    margin: 0 0 .2rem;
    letter-spacing: -.02em;
}
.page-title p {
    color: var(--muted);
    font-size: .85rem;
    margin: 0;
}

.section-label {
    font-family: 'JetBrains Mono', monospace;
    font-size: .65rem;
    font-weight: 600;
    letter-spacing: .14em;
    text-transform: uppercase;
    color: var(--orange);
    margin: 1.4rem 0 .7rem;
    padding-bottom: .45rem;
    border-bottom: 1px solid var(--border-dk);
}

div[data-testid="stNumberInput"] label,
div[data-testid="stSelectbox"] label,
div[data-testid="stTextInput"] label {
    font-size: .78rem !important;
    font-weight: 600 !important;
    color: var(--text-sm) !important;
    text-transform: uppercase;
    letter-spacing: .06em;
}
div[data-testid="stNumberInput"] input,
div[data-testid="stTextInput"] input {
    background: var(--input-bg) !important;
    border: 1px solid var(--border-dk) !important;
    border-radius: 5px !important;
    color: var(--text) !important;
    font-family: 'JetBrains Mono', monospace !important;
    font-size: .88rem !important;
}
div[data-testid="stSelectbox"] > div > div {
    background: var(--input-bg) !important;
    border: 1px solid var(--border-dk) !important;
    border-radius: 5px !important;
    font-size: .88rem !important;
    color: var(--text) !important;
}

div[data-testid="stFormSubmitButton"] button {
    background: linear-gradient(135deg, var(--orange) 0%, var(--orange-lt) 100%) !important;
    color: #0D0800 !important;
    border: none !important;
    border-radius: 6px !important;
    font-family: 'Sora', sans-serif !important;
    font-weight: 700 !important;
    font-size: 1rem !important;
    padding: .7rem 0 !important;
    letter-spacing: .02em;
}
div[data-testid="stFormSubmitButton"] button:hover {
    background: linear-gradient(135deg, var(--orange-lt) 0%, var(--orange) 100%) !important;
}

div[data-testid="stButton"] button {
    background: var(--surface2) !important;
    color: var(--text-sm) !important;
    border: 1px solid var(--border-dk) !important;
    border-radius: 5px !important;
    font-family: 'Sora', sans-serif !important;
    font-weight: 500 !important;
    font-size: .84rem !important;
}
div[data-testid="stButton"] button:hover {
    border-color: var(--green) !important;
    color: var(--green-lt) !important;
}

.result-card {
    background: var(--surface2);
    border: 1px solid var(--border-dk);
    border-left: 4px solid var(--green);
    border-radius: 0 8px 8px 0;
    padding: 1.5rem 1.8rem;
    margin-top: 1.2rem;
}
.result-card .r-label {
    font-size: .8rem;
    color: var(--muted);
    margin-bottom: .4rem;
    font-weight: 500;
    letter-spacing: .05em;
    text-transform: uppercase;
}
.result-card .r-value {
    font-family: 'JetBrains Mono', monospace;
    font-size: 2.8rem;
    font-weight: 600;
    color: var(--green-lt);
    line-height: 1;
}
.result-card .r-unit {
    font-size: .82rem;
    color: var(--muted);
    margin-top: .4rem;
}

.compare-row { display: flex; gap: 1rem; margin-top: 1rem; flex-wrap: wrap; }
.compare-box {
    background: var(--metric-bg);
    border: 1px solid var(--border-dk);
    border-radius: 6px;
    padding: .75rem 1.1rem;
    min-width: 140px;
}
.compare-box .ck {
    font-size: .7rem;
    color: var(--muted);
    text-transform: uppercase;
    letter-spacing: .07em;
    margin-bottom: .3rem;
    font-weight: 600;
}
.compare-box .cv {
    font-family: 'JetBrains Mono', monospace;
    font-size: 1.1rem;
    font-weight: 500;
    color: var(--text);
}
.compare-box.good .cv { color: var(--green-lt); }
.compare-box.warn .cv { color: var(--orange-lt); }

.err-banner {
    background: rgba(192,64,64,.15);
    border: 1px solid #7A2020;
    border-radius: 6px;
    padding: .85rem 1.1rem;
    color: #E08080;
    font-size: .87rem;
    margin-bottom: 1.2rem;
}

.status-row {
    display: flex;
    align-items: center;
    gap: .5rem;
    font-size: .84rem;
    margin-bottom: .4rem;
    color: var(--text-sm);
}
.dot-green {
    width: 8px;
    height: 8px;
    border-radius: 50%;
    background: var(--green);
    display: inline-block;
    flex-shrink: 0;
}
.dot-red {
    width: 8px;
    height: 8px;
    border-radius: 50%;
    background: var(--red);
    display: inline-block;
    flex-shrink: 0;
}

.sample-info {
    font-family: 'JetBrains Mono', monospace;
    font-size: .76rem;
    color: var(--muted);
    padding: .5rem 0;
}
.sample-info span {
    color: var(--orange-lt);
    font-weight: 600;
}

.note-warning {
    background: rgba(224,120,32,.12);
    border: 1px solid rgba(224,120,32,.45);
    color: var(--orange-lt);
    border-radius: 6px;
    padding: .75rem 1rem;
    font-size: .84rem;
    margin-top: 1rem;
}

[data-testid="stMetricLabel"] {
    font-size: .78rem !important;
    color: var(--muted) !important;
}
[data-testid="stMetricValue"] {
    font-size: 1.05rem !important;
    color: var(--text) !important;
    font-weight: 600 !important;
}
</style>
""",
    unsafe_allow_html=True,
)


# ─────────────────────────────────────────────
# Fallback categorical values
# ─────────────────────────────────────────────

DEFAULT_CROPS = sorted([
    "Arecanut", "Arhar/Tur", "Bajra", "Banana", "Barley", "Black pepper",
    "Cardamom", "Cashewnut", "Castor seed", "Coconut", "Coffee", "Cotton",
    "Cowpea", "Dry chillies", "Garlic", "Ginger", "Gram", "Groundnut",
    "Guar seed", "Horse-gram", "Jowar", "Jute", "Khesari", "Linseed",
    "Maize", "Masoor", "Mesta", "Moong", "Moth", "Niger seed", "Oilseeds",
    "Onion", "Other Rabi pulses", "Peas & beans", "Potato", "Ragi",
    "Rapeseed & Mustard", "Rice", "Rubber", "Safflower", "Sannhamp",
    "Sesamum", "Small millets", "Soyabean", "Sugarcane", "Sunflower",
    "Sweet potato", "Tapioca", "Tobacco", "Turmeric", "Urad", "Wheat",
])

DEFAULT_SEASONS = sorted(["Kharif", "Rabi", "Whole Year", "Summer", "Winter"])

DEFAULT_STATES = sorted([
    "Andhra Pradesh", "Assam", "Bihar", "Chhattisgarh", "Gujarat",
    "Haryana", "Himachal Pradesh", "Jammu and Kashmir", "Jharkhand",
    "Karnataka", "Kerala", "Madhya Pradesh", "Maharashtra", "Manipur",
    "Meghalaya", "Mizoram", "Nagaland", "Odisha", "Punjab", "Rajasthan",
    "Sikkim", "Tamil Nadu", "Telangana", "Tripura", "Uttar Pradesh",
    "Uttarakhand", "West Bengal",
])

ACTUAL_YIELD_COLUMNS = [
    "actual",
    "actual_yield",
    "yield",
    "target",
    "yield_kg_per_ha",
    "Yield",
    "Actual Yield",
]


# ─────────────────────────────────────────────
# Session state
# ─────────────────────────────────────────────

DEFAULT_SESSION = {
    "sample": None,
    "actual_yield": None,
    "actual_yield_col": None,
    "last_result": None,
    "prediction_history": [],
}

for key, value in DEFAULT_SESSION.items():
    if key not in st.session_state:
        st.session_state[key] = value


# ─────────────────────────────────────────────
# Data loading
# ─────────────────────────────────────────────

@st.cache_data
def load_test_data():
    if TEST_DATA_PATH.exists():
        return pd.read_parquet(TEST_DATA_PATH)
    return None


test_df = load_test_data()


def unique_or_default(df, column, fallback):
    if df is not None and column in df.columns:
        values = df[column].dropna().astype(str).unique().tolist()
        if values:
            return sorted(values)
    return fallback


all_crops = unique_or_default(test_df, "crop", DEFAULT_CROPS)
all_seasons = unique_or_default(test_df, "season", DEFAULT_SEASONS)
all_states = unique_or_default(test_df, "state", DEFAULT_STATES)


# ─────────────────────────────────────────────
# API helpers
# ─────────────────────────────────────────────

def api_get(path):
    try:
        response = requests.get(f"{API_BASE}{path}", timeout=8)
        response.raise_for_status()
        return response.json(), None
    except Exception as exc:
        return None, str(exc)


def api_post(path, payload):
    try:
        response = requests.post(f"{API_BASE}{path}", json=payload, timeout=15)
        response.raise_for_status()
        return response.json(), None
    except Exception as exc:
        return None, str(exc)


# ─────────────────────────────────────────────
# Random sample helpers
# ─────────────────────────────────────────────

def find_actual_yield_column(row):
    return next((col for col in ACTUAL_YIELD_COLUMNS if col in row.index), None)


def draw_random_sample():
    if test_df is None or len(test_df) == 0:
        st.warning("Test dataset not found.")
        return

    row = test_df.sample(1).iloc[0]
    actual_col = find_actual_yield_column(row)

    st.session_state.sample = row.to_dict()
    st.session_state.actual_yield_col = actual_col

    if actual_col is not None and pd.notna(row[actual_col]):
        st.session_state.actual_yield = float(row[actual_col])
    else:
        st.session_state.actual_yield = None


def get_sample_value(key, fallback):
    sample = st.session_state.sample

    if sample and key in sample and pd.notna(sample[key]):
        try:
            return type(fallback)(sample[key])
        except Exception:
            return fallback

    return fallback


def values_match(sample_value, submitted_value):
    if pd.isna(sample_value):
        return False

    if isinstance(submitted_value, (int, float)):
        try:
            return math.isclose(
                float(sample_value),
                float(submitted_value),
                rel_tol=1e-6,
                abs_tol=1e-6,
            )
        except Exception:
            return False

    return str(sample_value).strip() == str(submitted_value).strip()


def sample_matches_submission(sample, feature_payload):
    """
    Checks if the form still matches the loaded random sample.

    Only feature fields are checked.
    The target/actual column is intentionally excluded from the model input.
    """
    if not sample:
        return False

    for key, submitted_value in feature_payload.items():
        if key not in sample:
            continue

        if not values_match(sample[key], submitted_value):
            return False

    return True


# ─────────────────────────────────────────────
# Shared rendering helpers
# ─────────────────────────────────────────────

def render_hero(title, highlighted, subtitle):
    st.markdown(
        f"""
        <div class="hero">
            <div class="badge">AI-Powered Agriculture</div>
            <h1>{title} <span>{highlighted}</span></h1>
            <p>{subtitle}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_result_card(prediction, predicted_at):
    ts = predicted_at[:19].replace("T", " ") if predicted_at else "unknown time"

    st.markdown(
        f"""
        <div class="result-card">
            <div class="r-label">Estimated yield</div>
            <div class="r-value">{prediction:,.1f}</div>
            <div class="r-unit">kg / hectare &nbsp;·&nbsp; {ts} UTC</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_comparison(prediction, actual):
    if actual is None or pd.isna(actual):
        return

    err_abs = abs(float(prediction) - float(actual))
    err_pct = err_abs / float(actual) * 100 if float(actual) != 0 else 0.0
    quality = "good" if err_pct < 10 else "warn"

    st.markdown(
        f"""
        <div class="compare-row">
            <div class="compare-box">
                <div class="ck">Predicted</div>
                <div class="cv">{float(prediction):,.1f} kg/ha</div>
            </div>
            <div class="compare-box">
                <div class="ck">Actual</div>
                <div class="cv">{float(actual):,.1f} kg/ha</div>
            </div>
            <div class="compare-box {quality}">
                <div class="ck">Error</div>
                <div class="cv">{err_abs:,.1f} kg/ha ({err_pct:.1f}%)</div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


# ─────────────────────────────────────────────
# Health check + sidebar
# ─────────────────────────────────────────────

health, health_err = api_get("/health")
api_ok = health_err is None

with st.sidebar:
    st.markdown(
        "<div style='font-weight:700;font-size:1.1rem;margin-bottom:1.6rem;"
        "letter-spacing:-.02em;color:#F0E8D8'>🌾 AgriYield "
        "<span style=\"color:#E07820\">AI</span></div>",
        unsafe_allow_html=True,
    )


    st.markdown(
        "<div style='font-size:.72rem;font-weight:700;text-transform:uppercase;"
        "letter-spacing:.1em;color:#7A6040;margin-top:1.2rem;margin-bottom:.6rem'>System Status</div>",
        unsafe_allow_html=True,
    )

    if api_ok:
        db_ok = health.get("database", "") == "ok"
        st.markdown(
            f"""
            <div class="status-row"><span class="dot-green"></span> API online</div>
            <div class="status-row">
                <span class="{'dot-green' if db_ok else 'dot-red'}"></span>
                Database {'online' if db_ok else 'offline'}
            </div>
            """,
            unsafe_allow_html=True,
        )
    else:
        st.markdown(
            '<div class="status-row"><span class="dot-red"></span> API offline</div>',
            unsafe_allow_html=True,
        )
        st.caption(health_err)

    if st.session_state.prediction_history:
        st.markdown(
            f"<div style='font-size:.76rem;color:#A89060;margin-top:1.2rem'>"
            f"Predictions this session: "
            f"<span style='color:#7EC85A;font-weight:700'>{len(st.session_state.prediction_history)}</span>"
            f"</div>",
            unsafe_allow_html=True,
        )


# ─────────────────────────────────────────────
# Prediction page
# ─────────────────────────────────────────────

def prediction_page():
    render_hero(
        title="AgriYield",
        highlighted="Prediction",
        subtitle="Enter field parameters manually or load a random sample from the test dataset to estimate yield per hectare.",
    )

    if not api_ok:
        st.markdown(
            f'<div class="err-banner">⚠ Cannot reach the API at <code>{API_BASE}</code>. '
            f'Make sure the inference server is running.</div>',
            unsafe_allow_html=True,
        )

    col_btn, col_info = st.columns([1, 4])

    with col_btn:
        if st.button("↺  Random sample", use_container_width=True):
            draw_random_sample()
            st.rerun()

    with col_info:
        if st.session_state.sample and st.session_state.actual_yield is not None:
            st.markdown(
                f"<div class='sample-info'>sample loaded &nbsp;·&nbsp; actual yield: "
                f"<span>{st.session_state.actual_yield:,.1f} kg/ha</span></div>",
                unsafe_allow_html=True,
            )
        elif st.session_state.sample and st.session_state.actual_yield is None:
            st.markdown(
                "<div style='font-size:.8rem;color:#F09840;padding:.5rem 0'>"
                "sample loaded, but no actual yield column was found</div>",
                unsafe_allow_html=True,
            )
        elif test_df is None:
            st.markdown(
                "<div style='font-size:.8rem;color:#F09840;padding:.5rem 0'>"
                "⚠ dataset_test.parquet not found — random sampling unavailable</div>",
                unsafe_allow_html=True,
            )

    sample_crop = get_sample_value("crop", all_crops[0])
    sample_season = get_sample_value("season", all_seasons[0])
    sample_state = get_sample_value("state", all_states[0])

    crop_idx = all_crops.index(sample_crop) if sample_crop in all_crops else 0
    season_idx = all_seasons.index(sample_season) if sample_season in all_seasons else 0
    state_idx = all_states.index(sample_state) if sample_state in all_states else 0

    with st.form("predict_form"):
        st.markdown('<div class="section-label">Field identity</div>', unsafe_allow_html=True)

        c1, c2, c3 = st.columns(3)
        crop = c1.selectbox("Crop", all_crops, index=crop_idx)
        season = c2.selectbox("Season", all_seasons, index=season_idx)
        state = c3.selectbox("State / Region", all_states, index=state_idx)

        st.markdown('<div class="section-label">Climate</div>', unsafe_allow_html=True)

        c4, c5, c6, c7 = st.columns(4)
        avg_temp = c4.number_input(
            "Avg Temp (°C)",
            value=get_sample_value("avg_temperature", 26.0),
            step=0.5,
        )
        rainfall = c5.number_input(
            "Rainfall (mm)",
            value=get_sample_value("total_rainfall", 850.0),
            step=10.0,
        )
        solar_rad = c6.number_input(
            "Solar Rad (MJ/m²)",
            value=get_sample_value("avg_solar_radiation", 18.5),
            step=0.5,
        )
        humidity = c7.number_input(
            "Humidity (%)",
            value=get_sample_value("avg_humidity", 65.0),
            min_value=0.0,
            max_value=100.0,
            step=1.0,
        )

        st.markdown('<div class="section-label">Soil</div>', unsafe_allow_html=True)

        cs1, cs2, cs3, cs4 = st.columns(4)
        clay = cs1.number_input(
            "Clay (%)",
            min_value=0.0,
            value=get_sample_value("clay_content", 32.0),
            step=1.0,
        )
        nitrogen = cs2.number_input(
            "Nitrogen (kg/ha)",
            min_value=0.0,
            value=get_sample_value("nitrogen", 45.0),
            step=1.0,
        )
        ph = cs3.number_input(
            "pH",
            min_value=0.0,
            max_value=14.0,
            value=get_sample_value("ph", 6.8),
            step=0.1,
        )
        organic_carbon = cs4.number_input(
            "Organic C (%)",
            min_value=0.0,
            value=get_sample_value("organic_carbon", 1.2),
            step=0.1,
        )

        st.markdown("<br>", unsafe_allow_html=True)

        submitted = st.form_submit_button(
            "Run Prediction →",
            use_container_width=True,
            disabled=not api_ok,
        )

    feature_payload = {
        "crop": crop,
        "season": season,
        "state": state,
        "avg_temperature": avg_temp,
        "total_rainfall": rainfall,
        "avg_solar_radiation": solar_rad,
        "avg_humidity": humidity,
        "clay_content": clay,
        "nitrogen": nitrogen,
        "ph": ph,
        "organic_carbon": organic_carbon,
    }

    if submitted:
        sample_still_intact = sample_matches_submission(
            st.session_state.sample,
            feature_payload,
        )

        actual_for_this_prediction = (
            st.session_state.actual_yield
            if sample_still_intact
            else None
        )

        # CRITICAL FIX:
        # Your FastAPI schema has actual: Optional[float] = None.
        # Therefore the Streamlit UI must send `actual` to /predict.
        api_payload = {
            **feature_payload,
            "actual": actual_for_this_prediction,
        }

        with st.spinner("Running inference…"):
            result, err = api_post("/predict", api_payload)

        if err:
            st.error(f"Prediction failed: {err}")
            return

        prediction = float(result["prediction"])
        predicted_at = result.get("predicted_at", "")

        prediction_record = {
            **api_payload,
            "prediction": prediction,
            "predicted_at": predicted_at,
            "sample_still_intact": sample_still_intact,
            "actual_yield_col": st.session_state.actual_yield_col,
            "api_response": result,
        }

        st.session_state.last_result = prediction_record
        st.session_state.prediction_history.append(prediction_record)

        render_result_card(prediction, predicted_at)
        render_comparison(prediction, actual_for_this_prediction)

        if st.session_state.sample and actual_for_this_prediction is None:
            st.markdown(
                """
                <div class="note-warning">
                    Actual yield was not saved for this prediction because the submitted form
                    no longer exactly matches the loaded random sample. Manual predictions are stored with actual = NULL.
                </div>
                """,
                unsafe_allow_html=True,
            )

        st.markdown("<br>", unsafe_allow_html=True)

        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Crop", crop)
        m2.metric("Season", season)
        m3.metric("State", state)

    elif st.session_state.last_result:
        record = st.session_state.last_result
        actual_text = ""

        if record.get("actual") is not None:
            actual_text = f" · actual: {record['actual']:,.1f} kg/ha"

        st.markdown(
            f"<div style='font-family:JetBrains Mono,monospace;font-size:.76rem;"
            f"color:#7A6040;margin-top:1rem'>last result: "
            f"<span style='color:#7EC85A'>{record['prediction']:,.1f} kg/ha</span>"
            f"{actual_text}</div>",
            unsafe_allow_html=True,
        )


# ─────────────────────────────────────────────
# App entry point
# ─────────────────────────────────────────────

prediction_page()
