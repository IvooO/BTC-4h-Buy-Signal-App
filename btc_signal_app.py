# btc_signal_app.py
import streamlit as st
import pandas as pd
import numpy as np
import yfinance as yf
from sklearn.linear_model import LinearRegression
import altair as alt

st.set_page_config(page_title="BTC 4h Buy Signal App", layout="wide")
st.title("BTC 4h Buy Signal App")

# Sidebar controls
lookback_default = 50
std_mult_default = 2.0
period_default = "60d"

lookback = st.sidebar.number_input("Regression Lookback (candles)", min_value=10, max_value=200, value=lookback_default)
std_mult = st.sidebar.number_input("Std Dev Multiplier", min_value=0.5, max_value=5.0, value=std_mult_default)
period = st.sidebar.text_input("Fetch Period", value=period_default)

st.write("Fetching BTC 4h data...")
try:
    df = yf.download("BTC-USD", interval="4h", period=period)
    df = df[['Open','High','Low','Close','Volume']].copy()
    df.columns = ['open','high','low','close','volume']
except Exception as e:
    st.error(f"Error fetching BTC data: {e}")
    st.stop()

if df.empty:
    st.warning("No data fetched. Exiting.")
    st.stop()

lookback = min(lookback, len(df))

# --- Compute Regression Bands ---
def compute_regression_bands(df, lookback=50, std_mult=2.0):
    df = df.copy()
    df['reg'] = np.nan
    df['upper_band'] = np.nan
    df['lower_band'] = np.nan
    for i in range(lookback-1, len(df)):
        y = df['close'].iloc[i-lookback+1:i+1].values
        x = np.arange(lookback).reshape(-1,1)
        model = LinearRegression().fit(x, y)
        reg_line = model.predict(x)
        se = np.sqrt(np.mean((y - reg_line)**2))
        df.at[df.index[i], 'reg'] = reg_line[-1]
        df.at[df.index[i], 'upper_band'] = reg_line[-1] + std_mult*se
        df.at[df.index[i], 'lower_band'] = reg_line[-1] - std_mult*se
    return df

st.write("Computing regression bands...")
df = compute_regression_bands(df, lookback=lookback, std_mult=std_mult)

# --- Simplified Bullish OB detection ---
def detect_bullish_ob(df):
    ob_zones = []
    for i in range(1, len(df)):
        prev = df.iloc[i-1]
        curr = df.iloc[i]
        if prev['close'] < prev['open'] and curr['close'] > curr['open']:
            ob_zones.append({
                "idx": df.index[i],
                "type": "OB",
                "high": curr['high'],
                "low": curr['low']
            })
    return ob_zones

ob_zones = detect_bullish_ob(df)

# --- Generate Buy Signals ---
buy_signal_indices = []
for i in range(len(df)):
    row = df.iloc[i]
    if np.isnan(row['lower_band']):
        continue
    # Price retest
    cond1 = row['close'] <= row['lower_band']
    # OB tapped
    cond2 = False
    for zone in ob_zones:
        if row['low'] <= zone['high'] and row['high'] >= zone['low']:
            cond2 = True
            break
    if cond1 and cond2:
        buy_signal_indices.append(i)

# --- Display latest signal ---
st.subheader("Latest BTC 4h Candle")
latest = df.iloc[-1]
st.write(latest)

st.subheader("Latest Buy Signal Status")
if buy_signal_indices and buy_signal_indices[-1] == len(df)-1:
    st.success("✅ BUY SIGNAL! (current candle)")
else:
    st.info("No Buy Signal in the latest candle")

# --- Display all buy signals ---
st.subheader("Historical Buy Signals")
if buy_signal_indices:
    signals_df = df.iloc[buy_signal_indices][['open','high','low','close','volume','lower_band','reg','upper_band']].copy()
    signals_df['timestamp'] = signals_df.index
    signals_df = signals_df[['timestamp','open','high','low','close','volume','lower_band','reg','upper_band']]
    st.dataframe(signals_df)
    st.write(f"Last buy signal was at: {signals_df['timestamp'].iloc[-1]}")
else:
    st.write("No buy signals found in the historical data.")

# --- Plot chart with buy signals ---
st.subheader("BTC Price & Regression Bands with Buy Signals")

df_plot = df[['close','reg','upper_band','lower_band']].dropna().copy()
df_plot.reset_index(inplace=True)

if not df_plot.empty:
    base = alt.Chart(df_plot).encode(x='Datetime:T')
    close_line = base.mark_line(color='blue').encode(
        y='close:Q',
        tooltip=['Datetime:T','close:Q']
    )
    reg_line = base.mark_line(color='orange').encode(y='reg:Q')
    upper_line = base.mark_line(color='green').encode(y='upper_band:Q')
    lower_line = base.mark_line(color='red').encode(y='lower_band:Q')

    if buy_signal_indices:
        buy_df = df.iloc[buy_signal_indices].reset_index()
        buy_points = alt.Chart(buy_df).mark_point(shape='triangle', color='lime', size=100).encode(
            x='Datetime:T',
            y='close:Q',
            tooltip=['Datetime:T','close:Q']
        )
        chart = alt.layer(close_line, reg_line, upper_line, lower_line, buy_points)
    else:
        chart = alt.layer(close_line, reg_line, upper_line, lower_line)

    st.altair_chart(chart, use_container_width=True)
else:
    st.warning("Regression data not ready yet. Displaying close prices only.")
    st.line_chart(df['close'])
