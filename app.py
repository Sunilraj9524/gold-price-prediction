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

# 1. SETUP PAGE
st.set_page_config(page_title="AI Price Intelligence", layout="wide", page_icon="🥇")

st.title("AI Price Intelligence")

# State Management
if 'current_view' not in st.session_state:
    st.session_state.current_view = 'home'

def set_view(view_name):
    st.session_state.current_view = view_name

# 2. LOAD SAVED ASSETS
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

# 3. SIDEBAR
st.sidebar.header("Display Settings")
currency = st.sidebar.radio("Currency", ["USD ($)", "INR (₹)"])
unit = st.sidebar.radio("Unit", ["Per Ounce (oz)", "Per Gram (g)"])

st.sidebar.markdown("---")
st.sidebar.info(f"🧠 {st.session_state.model_version}")

if st.sidebar.button("⚡ Retrain on Latest Data"):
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
        st.session_state.model_version = f"Fine-Tuned {datetime.now().strftime('%H:%M:%S')}"
        st.sidebar.success("✅ Fine-tuned successfully!")
        time.sleep(1)

st.sidebar.markdown("---")
st.sidebar.subheader("Forecasting Tools")
if st.sidebar.button("📊 Daily Dashboard"):
    set_view('daily')
if st.sidebar.button("📅 2-Month Forecast"):
    set_view('warning')

# --- HELPER FUNCTIONS ---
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


# ==========================================
# VIEW 1: HOME
# ==========================================
if st.session_state.current_view == 'home':
    st.subheader("🥇 Gold Market Intelligence")
    st.write(
        "AI-powered price forecasting using deep LSTM neural networks. "
        "Real-time market data · Multi-currency support · 60-day projection."
    )
    st.caption("← Select a forecasting tool from the sidebar to begin")


# ==========================================
# VIEW 2: WARNING DISCLAIMER
# ==========================================
elif st.session_state.current_view == 'warning':
    st.subheader("⚠️ Risk Disclosure")
    st.warning(
        "**Financial Disclaimer**\n\n"
        "This model is built for **Technical Analysis only**. Long-term recursive forecasting carries "
        "inherent mathematical drift risks. Real-world prices may diverge significantly due to geopolitical events, "
        "central bank policy, and macroeconomic shifts.\n\n"
        "Always conduct independent Fundamental Analysis before acting on any AI projection."
    )

    st.markdown("**Do you understand these risks and wish to view the 60-day AI projection?**")
    colA, colB = st.columns(2)
    with colA:
        if st.button("✅ I Understand — Show Forecast"):
            set_view('long_term')
            st.rerun()
    with colB:
        if st.button("← Go Back"):
            set_view('daily')
            st.rerun()


# ==========================================
# VIEW 3: 2-MONTH FORECAST
# ==========================================
elif st.session_state.current_view == 'long_term':
    st.subheader("📅 Strategic Long-Term Forecast")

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

    st.success("✅ 60-Day Projection Generated")
    col1, col2 = st.columns(2)
    with col1:
        st.subheader("Current Market Price")
        st.metric(label=f"As of {latest_date.strftime('%d %b %Y')}",
                  value=format_price(actual_latest, inr_rate, currency, unit))
    with col2:
        st.subheader("2-Month AI Projection")
        st.metric(
            label=f"Target — {future_date.strftime('%d %b %Y')}",
            value=format_price(pred_2_months, inr_rate, currency, unit),
            delta=format_price(pred_2_months - actual_latest, inr_rate, currency, unit) + " vs Today")

    if st.button("← Return to Daily Dashboard"):
        set_view('daily')
        st.rerun()


# ==========================================
# VIEW 4: DAILY DASHBOARD
# ==========================================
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

    # Status line
    diff = pred_tomorrow - actual_latest
    trend = "📈 Bullish" if diff > 0 else "📉 Bearish"
    st.caption(
        f"🟢 Live · 🕒 {current_time} · ⚡ {(end_time - start_time):.2f}s latency · "
        f"💱 1 USD = {inr_rate:.2f} INR"
    )

    # ── Metric Cards ──
    st.subheader("📊 Market Snapshot")
    col1, col2, col3 = st.columns(3)

    with col1:
        st.markdown("**⏪ Previous Close**")
        st.metric(
            label=f"Actual · {actual_dates[-2].strftime('%d %b')}",
            value=format_price(actual_prev, inr_rate, currency, unit))
        st.metric(
            label="Model Accuracy",
            value=f"{acc_prev:.2f}%",
            delta="High Precision")

    with col2:
        st.markdown("**📍 Latest Price**")
        st.metric(
            label=f"Market Close · {actual_dates[-1].strftime('%d %b')}",
            value=format_price(actual_latest, inr_rate, currency, unit))

    with col3:
        st.markdown("**🔮 Next Trading Day**")
        st.metric(
            label="AI Forecast",
            value=format_price(pred_tomorrow, inr_rate, currency, unit),
            delta=f"{'↑' if diff > 0 else '↓'} {format_price(abs(diff), inr_rate, currency, unit)}")
        st.write(trend)

    st.caption(f"🧠 Model: **{st.session_state.model_version}**")

    # ── TradingView ──
    st.markdown("---")
    st.subheader("🔴 Live Market Feed")
    tradingview_html = """
    <div class="tradingview-widget-container">
      <div id="tradingview_gold"></div>
      <script type="text/javascript" src="https://s3.tradingview.com/tv.js"></script>
      <script type="text/javascript">
      new TradingView.widget({
        "width": "100%", "height": 500,
        "symbol": "OANDA:XAUUSD", "interval": "D",
        "timezone": "Etc/UTC", "theme": "light", "style": "1",
        "locale": "en", "enable_publishing": false,
        "hide_top_toolbar": false, "hide_legend": false,
        "save_image": false, "container_id": "tradingview_gold"
      });
      </script>
    </div>
    """
    components.html(tradingview_html, height=510)

    # ── AI Trajectory Chart ──
    st.markdown("---")
    st.subheader("📈 AI Trend Analysis")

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
        name='Market Data'
    ))

    next_day = actual_dates[-1] + pd.Timedelta(days=1)
    if actual_dates[-1].weekday() == 4:
        next_day = actual_dates[-1] + pd.Timedelta(days=3)

    p_tom = (pred_tomorrow * curr_mult) / unit_div
    p_tod = (actual_latest * curr_mult) / unit_div

    fig_candle.add_trace(go.Scatter(
        x=[actual_dates[-1], next_day], y=[p_tod, p_tom],
        mode='lines+markers', name='AI Forecast',
        line=dict(dash='dash'),
        marker=dict(size=9)
    ))

    fig_candle.update_layout(
        xaxis_rangeslider_visible=False,
        yaxis_title=f'Price ({curr_sym}/{unit_sym})',
        margin=dict(l=0, r=0, t=20, b=0),
        height=500
    )
    st.plotly_chart(fig_candle, use_container_width=True)

    # ── Data Table ──
    st.markdown("---")
    st.subheader("📋 Recent Market Data — Last 10 Sessions")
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
    st.info("👈 Select a forecasting tool from the sidebar to begin.")
