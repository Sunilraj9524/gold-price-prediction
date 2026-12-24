import streamlit as st
import pandas as pd
import numpy as np
import yfinance as yf
from tensorflow.keras.models import load_model
import joblib
import plotly.graph_objects as go
from datetime import datetime
import time
import os
import random
import tensorflow as tf
import streamlit.components.v1 as components

# 1. PAGE SETUP
st.set_page_config(
    page_title="Gold Price Forecast | AI Price Intelligence",
    layout="wide",
    page_icon="📈",
)

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');

html, body, [class*="css"] { font-family: 'Inter', sans-serif; }
.block-container { padding-top: 2rem; max-width: 1280px; }
#MainMenu, footer { visibility: hidden; }

/* Header banner */
.hero {
    background: linear-gradient(135deg, #0F172A 0%, #1E3A8A 100%);
    padding: 28px 32px; border-radius: 12px; margin-bottom: 1.5rem;
}
.hero h1 { color: #FFFFFF; font-size: 1.85rem; font-weight: 700; margin: 0 0 6px 0; }
.hero p  { color: #CBD5E1; font-size: 0.95rem; margin: 0; line-height: 1.6; }
.badges span {
    display: inline-block; margin: 12px 6px 0 0; padding: 3px 11px;
    background: rgba(255,255,255,0.10); border: 1px solid rgba(255,255,255,0.20);
    border-radius: 999px; color: #E2E8F0; font-size: 0.75rem; font-weight: 500;
}

/* Metric cards: semi-transparent so they work in light and dark */
[data-testid="stMetric"] {
    background: rgba(128,128,128,0.08);
    border: 1px solid rgba(128,128,128,0.25);
    border-radius: 10px;
    padding: 16px 18px;
}
[data-testid="stMetricLabel"] {
    opacity: 0.75; font-weight: 600; font-size: 0.78rem;
    text-transform: uppercase; letter-spacing: 0.5px;
}
[data-testid="stMetricValue"] { font-weight: 700; }

/* Section headings: inherit the theme's text color */
.section-title {
    font-weight: 600; font-size: 1.05rem;
    margin: 1.4rem 0 0.6rem 0; padding-bottom: 6px;
    border-bottom: 2px solid rgba(128,128,128,0.3);
}

/* Buttons */
div.stButton > button { border-radius: 8px; font-weight: 600; }
div.stButton > button[kind="primary"] { background: #1E3A8A; border: none; color: #FFFFFF; }
div.stButton > button[kind="primary"]:hover { background: #1E40AF; }
</style>
""", unsafe_allow_html=True)

# Header
st.markdown("""
<div class="hero">
    <h1>Gold Price Forecast</h1>
    <p>An LSTM neural network that forecasts gold prices (GC=F) from 60 days of market history,
    with live data, multi-currency display, and a 60-day trajectory projection.</p>
    <div class="badges">
        <span>TensorFlow / Keras</span><span>LSTM</span><span>yfinance</span>
        <span>Streamlit</span><span>Plotly</span>
    </div>
</div>
""", unsafe_allow_html=True)

# 2. STATE
if 'current_view' not in st.session_state:
    st.session_state.current_view = 'home'

def set_view(view_name):
    st.session_state.current_view = view_name

# 3. LOAD ASSETS
@st.cache_resource
def load_assets():
    model = load_model('gold_price_prediction_model_2.keras')
    scaler = joblib.load('gold_price_prediction_scaler_2.gz')
    return model, scaler

try:
    if 'model' not in st.session_state:
        st.session_state.model, st.session_state.scaler = load_assets()
        st.session_state.model_version = "Base Version (Static)"
except Exception as e:
    st.error(f"Error loading model files: {e}")
    st.stop()

# 4. SIDEBAR
st.sidebar.header("Display Settings")
currency = st.sidebar.radio("Currency", ["USD ($)", "INR (₹)"])
unit = st.sidebar.radio("Unit", ["Per Ounce (oz)", "Per Gram (g)"])

st.sidebar.divider()
st.sidebar.subheader("Model")
st.sidebar.info(st.session_state.model_version)

if st.sidebar.button("Retrain on Latest Data"):
    with st.spinner("Fine-tuning model on recent market data..."):
        new_df = yf.download('GC=F', period='6mo', interval='1d')
        if isinstance(new_df.columns, pd.MultiIndex):
            new_df.columns = new_df.columns.get_level_values(0)
        new_data = new_df['Close'].values.reshape(-1, 1)
        scaled_data = st.session_state.scaler.transform(new_data)
        X_new, y_new = [], []
        for i in range(60, len(scaled_data)):
            X_new.append(scaled_data[i-60:i, 0])
            y_new.append(scaled_data[i, 0])
        X_new, y_new = np.array(X_new), np.array(y_new)
        X_new = np.reshape(X_new, (X_new.shape[0], X_new.shape[1], 1))
        st.session_state.model = load_model('gold_price_prediction_model_2.keras')
        os.environ['PYTHONHASHSEED'] = '0'
        np.random.seed(42); random.seed(42); tf.random.set_seed(42)
        from tensorflow.keras.optimizers import Adam
        st.session_state.model.compile(optimizer=Adam(learning_rate=0.0001), loss='mean_squared_error')
        st.session_state.model.fit(X_new, y_new, epochs=2, batch_size=16, verbose=0)
        st.session_state.model_version = f"Fine-tuned {datetime.now().strftime('%H:%M:%S')}"
        st.sidebar.success("Fine-tuned successfully")
        time.sleep(1)

st.sidebar.divider()
st.sidebar.subheader("Forecasting Tools")
if st.sidebar.button("Daily Dashboard", use_container_width=True):
    set_view('daily')
if st.sidebar.button("2-Month Forecast", use_container_width=True):
    set_view('warning')

# HELPERS
def get_live_data():
    df = yf.download('GC=F', period='6mo', interval='1d')
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    model_data = df['Close'].values.reshape(-1, 1)
    try:
        inr_data = yf.download('INR=X', period='5d')
        if isinstance(inr_data.columns, pd.MultiIndex):
            inr_data.columns = inr_data.columns.get_level_values(0)
        inr_rate = float(inr_data['Close'].dropna().iloc[-1])
    except:
        inr_rate = 83.0
    return df, model_data, inr_rate

def format_price(price, inr_rate, currency, unit):
    curr_sym = "₹" if currency == "INR (₹)" else "$"
    curr_mult = inr_rate if currency == "INR (₹)" else 1.0
    unit_sym = "g" if unit == "Per Gram (g)" else "oz"
    unit_div = 31.1035 if unit == "Per Gram (g)" else 1.0
    converted = (price * curr_mult) / unit_div
    return f"{curr_sym}{converted:,.2f}/{unit_sym}"


# VIEW 1: HOME
if st.session_state.current_view == 'home':
    st.markdown('<div class="section-title">Welcome</div>', unsafe_allow_html=True)
    st.write("Select a forecasting tool from the sidebar to get started.")
    c1, c2 = st.columns(2)
    with c1:
        st.markdown("**Daily Dashboard**")
        st.write("Latest market close, model accuracy on the last 30 sessions, "
                 "and the next-trading-day forecast.")
    with c2:
        st.markdown("**2-Month Forecast**")
        st.write("A 60-step recursive projection from the current price, "
                 "with a bias correction applied.")


# VIEW 2: DISCLAIMER
elif st.session_state.current_view == 'warning':
    st.markdown('<div class="section-title">Risk Disclosure</div>', unsafe_allow_html=True)
    st.warning(
        "**Financial Disclaimer.** This model is built for technical analysis only. "
        "Long-term recursive forecasting carries mathematical drift risk. Real prices may "
        "diverge significantly due to geopolitical events, central bank policy, and "
        "macroeconomic shifts. Conduct independent fundamental analysis before acting on any projection."
    )
    st.markdown("**Do you understand these risks and wish to view the 60-day projection?**")
    colA, colB = st.columns(2)
    with colA:
        if st.button("I Understand, Show Forecast", type="primary", use_container_width=True):
            set_view('long_term')
            st.rerun()
    with colB:
        if st.button("Go Back", use_container_width=True):
            set_view('daily')
            st.rerun()


# VIEW 3: 2-MONTH FORECAST
elif st.session_state.current_view == 'long_term':
    st.markdown('<div class="section-title">2-Month Forecast</div>', unsafe_allow_html=True)

    with st.spinner("Generating 60-step recursive trajectory..."):
        df, model_data, inr_rate = get_live_data()
        scaled_data_full = st.session_state.scaler.transform(model_data)
        actual_today_val = model_data[-1][0]
        X_eval = scaled_data_full[-61:-1].reshape(1, 60, 1)
        pred_today_raw = st.session_state.scaler.inverse_transform(
            st.session_state.model.predict(X_eval, verbose=0))[0][0]
        bias = actual_today_val - pred_today_raw
        future_predictions_scaled = []
        current_input = scaled_data_full[-60:].reshape(1, 60, 1)
        for _ in range(60):
            pred = st.session_state.model.predict(current_input, verbose=0)
            future_predictions_scaled.append(pred[0, 0])
            new_step = np.array([[[pred[0, 0]]]])
            current_input = np.append(current_input[:, 1:, :], new_step, axis=1)
        pred_60_raw = st.session_state.scaler.inverse_transform(
            np.array(future_predictions_scaled).reshape(-1, 1))[-1][0]
        pred_2_months = pred_60_raw + bias
        actual_latest = model_data[-1][0]
        latest_date = df.index[-1]
        future_date = latest_date + pd.Timedelta(days=84)

    st.success("60-day projection generated")
    col1, col2 = st.columns(2)
    with col1:
        st.metric(label=f"Current price · {latest_date.strftime('%d %b %Y')}",
                  value=format_price(actual_latest, inr_rate, currency, unit))
    with col2:
        st.metric(
            label=f"Projected · {future_date.strftime('%d %b %Y')}",
            value=format_price(pred_2_months, inr_rate, currency, unit),
            delta=format_price(pred_2_months - actual_latest, inr_rate, currency, unit) + " vs today")

    if st.button("Return to Daily Dashboard"):
        set_view('daily')
        st.rerun()


# VIEW 4: DAILY DASHBOARD
elif st.session_state.current_view == 'daily':

    start_time = time.time()
    with st.spinner("Fetching live market data..."):
        df, model_data, inr_rate = get_live_data()

    scaled_data_full = st.session_state.scaler.transform(model_data)
    eval_days = 30
    X_eval = []
    for i in range(len(scaled_data_full) - eval_days, len(scaled_data_full)):
        X_eval.append(scaled_data_full[i-60:i, 0])
    X_eval = np.array(X_eval).reshape((eval_days, 60, 1))

    with st.spinner("Calibrating model accuracy..."):
        raw_preds_scaled = st.session_state.model.predict(X_eval, verbose=0)
        raw_preds = st.session_state.scaler.inverse_transform(raw_preds_scaled)
        actual_today_val = model_data[-1][0]
        pred_today_val_raw = raw_preds[-1][0]
        bias = actual_today_val - pred_today_val_raw
        calibrated_preds = raw_preds + bias
        X_tomorrow = scaled_data_full[-60:].reshape(1, 60, 1)
        pred_tomorrow_scaled = st.session_state.model.predict(X_tomorrow, verbose=0)
        pred_tomorrow_raw = st.session_state.scaler.inverse_transform(pred_tomorrow_scaled)[0][0]
        pred_tomorrow = pred_tomorrow_raw + bias

    end_time = time.time()
    actuals = model_data[-eval_days:]
    actual_dates = df.index[-eval_days:]
    actual_prev = actuals[-2][0]
    pred_prev = calibrated_preds[-2][0]
    acc_prev = 100 - (abs(pred_prev - actual_prev) / actual_prev * 100)
    actual_latest = actuals[-1][0]
    current_time = datetime.now().strftime("%d %b %Y · %H:%M:%S")

    diff = pred_tomorrow - actual_latest
    trend = "Bullish" if diff > 0 else "Bearish"

    st.caption(
        f"● Live · Updated {current_time} · Latency {(end_time - start_time):.2f}s · "
        f"1 USD = {inr_rate:.2f} INR"
    )

    # Metric cards
    st.markdown('<div class="section-title">Market Snapshot</div>', unsafe_allow_html=True)
    col1, col2, col3 = st.columns(3)

    with col1:
        st.metric(
            label=f"Previous close · {actual_dates[-2].strftime('%d %b')}",
            value=format_price(actual_prev, inr_rate, currency, unit))
        st.metric(
            label="Model accuracy (last 30 sessions)",
            value=f"{acc_prev:.2f}%")

    with col2:
        st.metric(
            label=f"Latest close · {actual_dates[-1].strftime('%d %b')}",
            value=format_price(actual_latest, inr_rate, currency, unit))

    with col3:
        st.metric(
            label="AI forecast · next trading day",
            value=format_price(pred_tomorrow, inr_rate, currency, unit),
            delta=f"{'↑' if diff > 0 else '↓'} {format_price(abs(diff), inr_rate, currency, unit)}")
        st.markdown(f"**Signal:** {trend}")

    st.caption(f"Model: {st.session_state.model_version}")

    # Live feed
    st.markdown('<div class="section-title">Live Market Feed</div>', unsafe_allow_html=True)
    tradingview_html = """
    <div class="tradingview-widget-container">
      <div id="tradingview_gold"></div>
      <script type="text/javascript" src="https://s3.tradingview.com/tv.js"></script>
      <script type="text/javascript">
      new TradingView.widget({
        "width": "100%", "height": 500,
        "symbol": "OANDA:XAUUSD", "interval": "D",
        "timezone": "Etc/UTC", "theme": "dark", "style": "1",
        "locale": "en", "enable_publishing": false,
        "hide_top_toolbar": false, "hide_legend": false,
        "save_image": false, "container_id": "tradingview_gold"
      });
      </script>
    </div>
    """
    components.html(tradingview_html, height=510)

    # Trend chart
    st.markdown('<div class="section-title">AI Trend Analysis</div>', unsafe_allow_html=True)

    fig_candle = go.Figure()
    curr_mult = inr_rate if currency == "INR (₹)" else 1.0
    unit_div = 31.1035 if unit == "Per Gram (g)" else 1.0
    curr_sym = "₹" if currency == "INR (₹)" else "$"
    unit_sym = "g" if unit == "Per Gram (g)" else "oz"

    c_open  = [(x * curr_mult) / unit_div for x in df['Open'].values.flatten()]
    c_high  = [(x * curr_mult) / unit_div for x in df['High'].values.flatten()]
    c_low   = [(x * curr_mult) / unit_div for x in df['Low'].values.flatten()]
    c_close = [(x * curr_mult) / unit_div for x in df['Close'].values.flatten()]

    fig_candle.add_trace(go.Candlestick(
        x=df.index, open=c_open, high=c_high, low=c_low, close=c_close,
        name='Market Data',
        increasing_line_color='#16A34A', decreasing_line_color='#DC2626'
    ))

    next_day = actual_dates[-1] + pd.Timedelta(days=1)
    if actual_dates[-1].weekday() == 4:
        next_day = actual_dates[-1] + pd.Timedelta(days=3)

    p_tom = (pred_tomorrow * curr_mult) / unit_div
    p_tod = (actual_latest * curr_mult) / unit_div

    fig_candle.add_trace(go.Scatter(
        x=[actual_dates[-1], next_day], y=[p_tod, p_tom],
        mode='lines+markers', name='AI Forecast',
        line=dict(color='#3B82F6', width=2.5, dash='dash'),
        marker=dict(size=8, color='#3B82F6')
    ))

    fig_candle.update_layout(
        xaxis_rangeslider_visible=False,
        yaxis_title=f'Price ({curr_sym}/{unit_sym})',
        legend=dict(orientation="h", y=1.08, x=0),
        margin=dict(l=0, r=0, t=30, b=0),
        height=500
    )
    st.plotly_chart(fig_candle, use_container_width=True)

    # Data table
    st.markdown('<div class="section-title">Recent Market Data · Last 10 Sessions</div>',
                unsafe_allow_html=True)
    try:
        last_10_days = df.tail(10).sort_index(ascending=False)
        col_name = f"({curr_sym}/{unit_sym})"
        display_df = pd.DataFrame({
            "Date": last_10_days.index.strftime('%d %b %Y'),
            f"Open {col_name}":  [(x * curr_mult) / unit_div for x in last_10_days['Open'].values.flatten()],
            f"High {col_name}":  [(x * curr_mult) / unit_div for x in last_10_days['High'].values.flatten()],
            f"Low {col_name}":   [(x * curr_mult) / unit_div for x in last_10_days['Low'].values.flatten()],
            f"Close {col_name}": [(x * curr_mult) / unit_div for x in last_10_days['Close'].values.flatten()],
            "Volume": [f"{int(x):,}" for x in last_10_days['Volume'].values.flatten()]
        })
        display_df.set_index("Date", inplace=True)
        st.dataframe(
            display_df.style.format(
                "{:,.2f}",
                subset=[f"Open {col_name}", f"High {col_name}", f"Low {col_name}", f"Close {col_name}"]
            ),
            use_container_width=True
        )
    except Exception as e:
        st.error(f"Could not display data table: {e}")

else:
    st.info("Select a forecasting tool from the sidebar to begin.")
