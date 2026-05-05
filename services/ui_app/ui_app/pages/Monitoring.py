"""
pages/1_monitoring.py  –  CropYield AI
Monitoring: KPIs, charts, full predictions table
"""
import os
import requests
import pandas as pd
import numpy as np
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go
from datetime import datetime, timezone

API_BASE = "http://inference_api:8000"
ROWS_PER_PAGE = 25
DASHBOARD_PASS = "testpassword"

if not DASHBOARD_PASS:
    st.error("CRITICAL: DASHBOARD_PASS not found in environment variables.")
    st.stop()

# ─────────────────────────────────────────────
# Page config
# ─────────────────────────────────────────────

st.set_page_config(
    page_title="Monitoring — AgriYield AI",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ─────────────────────────────────────────────
# CSS  –  brown / black / green / orange palette
# ─────────────────────────────────────────────

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Sora:wght@300;400;500;600;700&family=JetBrains+Mono:wght@400;500;600&display=swap');

:root {
    --bg:        #1A1208;
    --bg2:       #211608;
    --surface:   #2C1E0A;
    --surface2:  #3A2810;
    --border:    #4A3418;
    --border-dk: #5C4220;
    --green:     #5EA832;
    --green-dk:  #4A8A22;
    --green-lt:  #7EC85A;
    --text:      #F0E8D8;
    --text-sm:   #D4C8A8;
    --muted:     #A89060;
    --hint:      #7A6040;
    --orange:    #E07820;
    --orange-lt: #F09840;
    --brown:     #8B5E2A;
    --brown-lt:  #B07840;
    --red:       #C04040;
    --metric-bg: #2A1C08;
    --input-bg:  #211608;
}

html, body, [class*="css"] {
    font-family: 'Sora', sans-serif;
    background-color: var(--bg);
    color: var(--text);
    font-size: 15px;
}
#MainMenu, footer, header { visibility: hidden; }
.block-container { padding: 2rem 2.5rem 3rem; max-width: 1300px; }

section[data-testid="stSidebar"] {
    background: var(--bg2);
    border-right: 2px solid var(--border-dk);
}
section[data-testid="stSidebar"] * { color: var(--text) !important; }

.page-title {
    margin-bottom: 1.6rem;
    padding-bottom: 1rem;
    border-bottom: 2px solid var(--border-dk);
}
.page-title h1 {
    font-size: 1.6rem;
    font-weight: 700;
    color: var(--text);
    margin: 0 0 .25rem;
    letter-spacing: -.025em;
}
.page-title h1 span { color: var(--orange); }
.page-title p { color: var(--muted); font-size: .87rem; margin: 0; font-weight: 300; }

.section-label {
    font-family: 'JetBrains Mono', monospace;
    font-size: .65rem;
    font-weight: 600;
    letter-spacing: .14em;
    text-transform: uppercase;
    color: var(--orange);
    margin: 1.6rem 0 .75rem;
    padding-bottom: .45rem;
    border-bottom: 1px solid var(--border-dk);
}

/* ── KPI cards ── */
.kpi {
    background: var(--surface2);
    border: 1px solid var(--border-dk);
    border-radius: 6px;
    padding: 1rem 1.2rem;
    position: relative;
    overflow: hidden;
}
.kpi::after {
    content: '';
    position: absolute;
    top: 0; left: 0;
    width: 3px; height: 100%;
    background: var(--brown);
    border-radius: 6px 0 0 6px;
}
.kpi.green::after { background: var(--green); }
.kpi.amber::after { background: var(--orange); }
.kpi.red::after   { background: var(--red); }
.kpi .val {
    font-family: 'JetBrains Mono', monospace;
    font-size: 1.55rem;
    font-weight: 600;
    color: var(--text);
    line-height: 1;
    margin-bottom: .35rem;
}
.kpi .lbl {
    font-size: .7rem;
    font-weight: 600;
    text-transform: uppercase;
    letter-spacing: .08em;
    color: var(--muted);
}
.kpi.green .val { color: var(--green-lt); }
.kpi.amber .val { color: var(--orange-lt); }
.kpi.red   .val { color: #E07070; }

/* ── Auth box ── */
.auth-box {
    background: var(--surface2);
    border: 1px solid var(--border-dk);
    border-radius: 8px;
    padding: 2rem 2.2rem;
    max-width: 340px;
    margin: 3rem auto 0;
}
.auth-box h2 {
    font-size: 1.1rem;
    font-weight: 700;
    margin: 0 0 .25rem;
    color: var(--text);
    letter-spacing: -.02em;
}
.auth-box p { color: var(--muted); font-size: .84rem; margin: 0 0 1.2rem; }

div[data-testid="stTextInput"] input {
    background: var(--input-bg) !important;
    border: 1px solid var(--border-dk) !important;
    border-radius: 5px !important;
    font-size: .88rem !important;
    color: var(--text) !important;
}
div[data-testid="stTextInput"] input:focus {
    border-color: var(--orange) !important;
    box-shadow: 0 0 0 2px rgba(224,120,32,.18) !important;
}

div[data-testid="stButton"] button {
    background: var(--surface2) !important;
    color: var(--text-sm) !important;
    border: 1px solid var(--border-dk) !important;
    border-radius: 5px !important;
    font-family: 'Sora', sans-serif !important;
    font-weight: 500 !important;
    font-size: .85rem !important;
}
div[data-testid="stButton"] button:hover {
    border-color: var(--green) !important;
    color: var(--green-lt) !important;
}
div[data-testid="stButton"] button[kind="primary"] {
    background: linear-gradient(135deg, var(--orange) 0%, var(--orange-lt) 100%) !important;
    color: #0D0800 !important;
    border: none !important;
    font-weight: 700 !important;
}
div[data-testid="stButton"] button[kind="primary"]:hover {
    background: linear-gradient(135deg, var(--orange-lt) 0%, var(--orange) 100%) !important;
}

div[data-testid="stDataFrame"] {
    border: 1px solid var(--border-dk) !important;
    border-radius: 6px;
    overflow: hidden;
}

.status-row { display: flex; align-items: center; gap: .5rem; font-size: .84rem; margin-bottom: .4rem; color: var(--text-sm); }
.dot-green  { width:8px;height:8px;border-radius:50%;background:var(--green);display:inline-block;flex-shrink:0; }
.dot-red    { width:8px;height:8px;border-radius:50%;background:var(--red);  display:inline-block;flex-shrink:0; }

.page-info {
    font-family: 'JetBrains Mono', monospace;
    font-size: .72rem;
    color: var(--hint);
    text-align: center;
    padding: .55rem 0;
}

/* Download button */
div[data-testid="stDownloadButton"] button {
    background: var(--surface2) !important;
    color: var(--orange-lt) !important;
    border: 1px solid var(--border-dk) !important;
    border-radius: 5px !important;
    font-family: 'Sora', sans-serif !important;
    font-weight: 600 !important;
    font-size: .85rem !important;
}
div[data-testid="stDownloadButton"] button:hover {
    border-color: var(--orange) !important;
}
</style>
""", unsafe_allow_html=True)

# ─────────────────────────────────────────────
# Plotly theme  –  dark earthy palette
# ─────────────────────────────────────────────

CHART = dict(
    paper_bgcolor="#2C1E0A",
    plot_bgcolor="#211608",
    font_family="Sora, sans-serif",
    font_color="#A89060",
    font_size=12,
    title_font_family="Sora, sans-serif",
    title_font_color="#F0E8D8",
    title_font_size=14,
    margin=dict(t=40, b=20, l=20, r=20),
    xaxis=dict(gridcolor="#3A2810", zerolinecolor="#3A2810", color="#A89060"),
    yaxis=dict(gridcolor="#3A2810", zerolinecolor="#3A2810", color="#A89060"),
)

GREEN_SCALE  = ["#3A2810", "#5EA832", "#7EC85A"]
ORANGE_SCALE = ["#3A2810", "#E07820", "#F09840"]

# ─────────────────────────────────────────────
# Session state
# ─────────────────────────────────────────────

if "auth_ok"    not in st.session_state: st.session_state.auth_ok    = False
if "table_page" not in st.session_state: st.session_state.table_page = 0

# ─────────────────────────────────────────────
# API helper
# ─────────────────────────────────────────────

def api_get(path):
    try:
        r = requests.get(f"{API_BASE}{path}", timeout=10)
        r.raise_for_status()
        return r.json(), None
    except Exception as e:
        return None, str(e)

# ─────────────────────────────────────────────
# Sidebar
# ─────────────────────────────────────────────

health, _ = api_get("/health")
api_ok     = health is not None

with st.sidebar:
    st.markdown(
        "<div style='font-weight:700;font-size:1.1rem;margin-bottom:1.6rem;"
        "letter-spacing:-.02em;color:#F0E8D8'>🌾 AgriYield <span style=\"color:#E07820\">AI</span></div>",
        unsafe_allow_html=True,
    )
    st.markdown(
        "<div style='font-size:.72rem;font-weight:700;text-transform:uppercase;"
        "letter-spacing:.1em;color:#7A6040;margin-bottom:.6rem'>System Status</div>",
        unsafe_allow_html=True,
    )
    if api_ok:
        db_ok = health.get("database") == "ok"
        st.markdown(f"""
        <div class="status-row"><span class="dot-green"></span> API online</div>
        <div class="status-row">
            <span class="{'dot-green' if db_ok else 'dot-red'}"></span>
            Database {'online' if db_ok else 'offline'}
        </div>
        """, unsafe_allow_html=True)
    else:
        st.markdown(
            '<div class="status-row"><span class="dot-red"></span> API offline</div>',
            unsafe_allow_html=True,
        )

    if st.session_state.auth_ok:
        st.markdown("<br>", unsafe_allow_html=True)
        if st.button("Sign out"):
            st.session_state.auth_ok = False
            st.rerun()

# ─────────────────────────────────────────────
# Page title
# ─────────────────────────────────────────────

st.markdown("""
<div class="page-title">
    <h1>📊 <span>Monitoring</span> Dashboard</h1>
    <p>KPIs, prediction trends, and full prediction history</p>
</div>
""", unsafe_allow_html=True)

# ─────────────────────────────────────────────
# Auth gate
# ─────────────────────────────────────────────

if not st.session_state.auth_ok:
    _, col, _ = st.columns([1, 1.1, 1])
    with col:
        st.markdown('<div class="auth-box"><h2>Sign in</h2><p>Dashboard access required</p>', unsafe_allow_html=True)
        pwd = st.text_input("Password", type="password", label_visibility="collapsed", placeholder="Password")
        if st.button("Continue →", type="primary", use_container_width=True):
            if pwd == DASHBOARD_PASS:
                st.session_state.auth_ok = True
                st.rerun()
            else:
                st.error("Incorrect password.")
        st.markdown("</div>", unsafe_allow_html=True)
    st.stop()

# ─────────────────────────────────────────────
# Load predictions
# ─────────────────────────────────────────────

with st.spinner("Loading…"):
    rows, err = api_get("/predictions")

if err:
    st.error(f"Could not load data: {err}")
    st.stop()

if not rows:
    st.info("No predictions yet. Run a prediction first.")
    st.stop()

df = pd.DataFrame(rows)

if "created_at" in df.columns:
    df["created_at"] = pd.to_datetime(df["created_at"], utc=True, errors="coerce")
    df["date"]       = df["created_at"].dt.date

for col in ["prediction", "actual"]:
    if col in df.columns:
        df[col] = pd.to_numeric(df[col], errors="coerce")

df_eval  = df[df["actual"].notna()].copy()
has_eval = len(df_eval) > 0

if has_eval:
    df_eval["abs_error"] = (df_eval["prediction"] - df_eval["actual"]).abs()
    df_eval["pct_error"] = df_eval["abs_error"] / df_eval["actual"].abs() * 100
    mae  = df_eval["abs_error"].mean()
    rmse = np.sqrt((df_eval["abs_error"] ** 2).mean())
    mape = df_eval["pct_error"].mean()

# ─────────────────────────────────────────────
# KPIs
# ─────────────────────────────────────────────

st.markdown('<div class="section-label">Overview</div>', unsafe_allow_html=True)

total = len(df)
avg_p = df["prediction"].mean()
# max_p = df["prediction"].max()
# min_p = df["prediction"].min()
today = int((df["date"] == datetime.now(timezone.utc).date()).sum()) if "date" in df.columns else "—"

k1, k2, k3 = st.columns(3)
for col, val, lbl, cls in [
    (k1, total,           "Total Predictions", ""),
    (k2, f"{avg_p:,.1f}", "Avg Yield  kg/ha",  "green"),
    (k3, today,           "Today",              ""),
]:
    col.markdown(
        f'<div class="kpi {cls}"><div class="val">{val}</div><div class="lbl">{lbl}</div></div>',
        unsafe_allow_html=True,
    )

if has_eval:
    st.markdown(
        f'<div class="section-label">Model error &nbsp;'
        f'<span style="font-weight:300;text-transform:none;letter-spacing:0;font-size:.7rem;color:#A89060">'
        f'({len(df_eval)} predictions with actual yield)</span></div>',
        unsafe_allow_html=True,
    )
    e1, e2, e3, _ = st.columns(4)
    for col, val, lbl, cls in [
        (e1, f"{mae:,.1f}",  "MAE  kg/ha",  "amber"),
        (e2, f"{rmse:,.1f}", "RMSE  kg/ha", "amber"),
        (e3, f"{mape:.1f}%", "MAPE",        "green" if mape < 10 else "amber"),
    ]:
        col.markdown(
            f'<div class="kpi {cls}"><div class="val">{val}</div><div class="lbl">{lbl}</div></div>',
            unsafe_allow_html=True,
        )

# ─────────────────────────────────────────────
# Charts
# ─────────────────────────────────────────────

st.markdown('<div class="section-label">Distribution</div>', unsafe_allow_html=True)
c1, c2 = st.columns(2)

with c1:
    fig = px.histogram(
        df, x="prediction", nbins=30,
        labels={"prediction": "Yield (kg/ha)", "count": ""},
        title="Yield distribution",
        color_discrete_sequence=["#5EA832"],
    )
    fig.update_layout(**CHART)
    st.plotly_chart(fig, use_container_width=True)

with c2:
    if "crop" in df.columns and df["crop"].notna().any():
        crop_avg = (
            df.groupby("crop")["prediction"]
            .mean().reset_index()
            .sort_values("prediction", ascending=True)
        )
        fig2 = px.bar(
            crop_avg, x="prediction", y="crop", orientation="h",
            labels={"prediction": "Avg yield (kg/ha)", "crop": ""},
            title="Average yield by crop",
            color="prediction",
            color_continuous_scale=GREEN_SCALE,
        )
        fig2.update_layout(**CHART, coloraxis_showscale=False)
        st.plotly_chart(fig2, use_container_width=True)

st.markdown('<div class="section-label">Trends</div>', unsafe_allow_html=True)
c3, c4 = st.columns(2)

with c3:
    if "date" in df.columns and df["date"].notna().any():
        daily = (
            df.groupby("date")["prediction"]
            .mean().reset_index()
            .rename(columns={"prediction": "avg_yield"})
        )
        fig3 = go.Figure(go.Scatter(
            x=daily["date"], y=daily["avg_yield"],
            mode="lines+markers",
            line=dict(color="#E07820", width=2.2),
            marker=dict(color="#F09840", size=5),
            fill="tozeroy",
            fillcolor="rgba(224,120,32,0.08)",
        ))
        fig3.update_layout(title="Daily average yield", showlegend=False, **CHART)
        st.plotly_chart(fig3, use_container_width=True)

with c4:
    if "season" in df.columns and df["season"].notna().any():
        s_avg = (
            df.groupby("season")["prediction"]
            .mean().reset_index()
            .sort_values("prediction", ascending=False)
        )
        fig4 = px.bar(
            s_avg, x="season", y="prediction",
            labels={"prediction": "Avg yield (kg/ha)", "season": ""},
            title="Average yield by season",
            color="prediction",
            color_continuous_scale=ORANGE_SCALE,
        )
        fig4.update_layout(**CHART, coloraxis_showscale=False)
        st.plotly_chart(fig4, use_container_width=True)

if has_eval:
    st.markdown('<div class="section-label">Predicted vs actual</div>', unsafe_allow_html=True)
    sc1, sc2 = st.columns(2)

    with sc1:
        fig5 = px.scatter(
            df_eval, x="actual", y="prediction",
            labels={"actual": "Actual yield (kg/ha)", "prediction": "Predicted yield (kg/ha)"},
            title="Predicted vs actual",
            color_discrete_sequence=["#5EA832"],
            opacity=0.70,
        )
        mn = min(df_eval["actual"].min(), df_eval["prediction"].min())
        mx = max(df_eval["actual"].max(), df_eval["prediction"].max())
        fig5.add_shape(type="line", x0=mn, y0=mn, x1=mx, y1=mx,
                       line=dict(color="#E07820", width=1.8, dash="dot"))
        fig5.update_layout(**CHART)
        sc1.plotly_chart(fig5, use_container_width=True)

    with sc2:
        fig6 = px.histogram(
            df_eval, x="abs_error", nbins=25,
            labels={"abs_error": "Absolute error (kg/ha)", "count": ""},
            title="Error distribution",
            color_discrete_sequence=["#E07820"],
        )
        fig6.update_layout(**CHART)
        sc2.plotly_chart(fig6, use_container_width=True)

# ─────────────────────────────────────────────
# Predictions table
# ─────────────────────────────────────────────

st.markdown('<div class="section-label">Prediction log</div>', unsafe_allow_html=True)

show_cols = [c for c in
    ["id", "created_at", "crop", "season", "state", "avg_temperature", "total_rainfall", "avg_solar_radiation", "avg_humidity",
     "clay_content", "nitrogen", "ph", "organic_carbon","prediction", "actual"]
    if c in df.columns
]
df_show = df[show_cols].copy()

if "prediction" in df_show.columns: df_show["prediction"] = df_show["prediction"].round(2)
if "actual"     in df_show.columns: df_show["actual"]     = df_show["actual"].round(2)
if "created_at" in df_show.columns: df_show["created_at"] = df_show["created_at"].dt.strftime("%Y-%m-%d %H:%M")

total_pages = max(1, (len(df_show) - 1) // ROWS_PER_PAGE + 1)
page        = min(st.session_state.table_page, total_pages - 1)
start       = page * ROWS_PER_PAGE

st.dataframe(
    df_show.iloc[start : start + ROWS_PER_PAGE],
    use_container_width=True,
    hide_index=True,
    column_config={
        "prediction": st.column_config.NumberColumn("Predicted (kg/ha)", format="%.2f"),
        "actual":     st.column_config.NumberColumn("Actual (kg/ha)",    format="%.2f"),
    },
)

n1, n2, n3 = st.columns([1, 3, 1])
with n1:
    if st.button("← Prev", disabled=page == 0):
        st.session_state.table_page = page - 1
        st.rerun()
with n2:
    st.markdown(
        f'<div class="page-info">page {page + 1} / {total_pages} · {len(df_show)} rows</div>',
        unsafe_allow_html=True,
    )
with n3:
    if st.button("Next →", disabled=page >= total_pages - 1):
        st.session_state.table_page = page + 1
        st.rerun()

st.markdown("<br>", unsafe_allow_html=True)
st.download_button(
    "⬇  Export CSV",
    data      = df_show.to_csv(index=False).encode("utf-8"),
    file_name = f"predictions_{datetime.now().strftime('%Y%m%d_%H%M')}.csv",
    mime      = "text/csv",
)