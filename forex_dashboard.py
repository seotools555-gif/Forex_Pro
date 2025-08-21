
import streamlit as st
import yfinance as yf
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import requests
import datetime
import nltk
from nltk.sentiment.vader import SentimentIntensityAnalyzer

# Ensure NLTK data
try:
    nltk.data.find('sentiment/vader_lexicon')
except LookupError:
    nltk.download('vader_lexicon')

sia = SentimentIntensityAnalyzer()

st.set_page_config(page_title="Forex Dashboard", layout="wide")

st.title("📊 Forex Dashboard – Live Analysis with Candlesticks & Market Flow")

# Sidebar
st.sidebar.header("Settings")
balance = float(st.sidebar.text_input("Account Balance (USD)", "100000"))

# Forex pairs
MAJOR_PAIRS = [
    "EURUSD=X", "GBPUSD=X", "USDJPY=X", "USDCHF=X", "AUDUSD=X", "NZDUSD=X", "USDCAD=X"
]
CROSS_PAIRS = [
    "EURGBP=X", "EURJPY=X", "GBPJPY=X", "AUDJPY=X", "CHFJPY=X", "NZDJPY=X", "EURAUD=X", "GBPAUD=X"
]
EXOTIC_PAIRS = [
    "USDINR=X", "USDSGD=X", "USDHKD=X", "USDTRY=X"
]

all_pairs = MAJOR_PAIRS + CROSS_PAIRS + EXOTIC_PAIRS
selected_pairs = st.sidebar.multiselect("Select pairs to analyze", all_pairs, default=MAJOR_PAIRS)

# News sentiment
def get_news_sentiment(query="forex"):
    api_key = st.secrets.get("NEWSAPI_KEY", None)
    if not api_key:
        return 0
    url = f"https://newsapi.org/v2/everything?q={query}&language=en&apiKey={api_key}&pageSize=5"
    try:
        r = requests.get(url)
        data = r.json()
        scores = []
        for a in data.get("articles", []):
            s = sia.polarity_scores(a["title"])
            scores.append(s["compound"])
        return np.mean(scores) if scores else 0
    except:
        return 0

# Technical indicators
def compute_indicators(df):
    df["EMA20"] = df["Close"].ewm(span=20).mean()
    df["EMA50"] = df["Close"].ewm(span=50).mean()
    df["RSI"] = compute_rsi(df["Close"])
    return df

def compute_rsi(series, period=14):
    delta = series.diff()
    up = delta.clip(lower=0)
    down = -1 * delta.clip(upper=0)
    ma_up = up.rolling(period).mean()
    ma_down = down.rolling(period).mean()
    rs = ma_up / ma_down
    rsi = 100 - (100/(1+rs))
    return rsi

# Candlestick pattern detection
def detect_candlestick_patterns(df):
    if df is None or len(df) < 3:
        return "No Data"
    last = df.iloc[-1]
    prev = df.iloc[-2]
    body = last['Close'] - last['Open']
    prev_body = prev['Close'] - prev['Open']
    candle_range = last['High'] - last['Low']
    upper_shadow = last['High'] - max(last['Close'], last['Open'])
    lower_shadow = min(last['Close'], last['Open']) - last['Low']
    if body > 0 and prev_body < 0 and last['Close'] > prev['Open'] and last['Open'] < prev['Close']:
        return "Bullish Engulfing"
    if body < 0 and prev_body > 0 and last['Open'] > prev['Close'] and last['Close'] < prev['Open']:
        return "Bearish Engulfing"
    if abs(body) <= 0.1 * candle_range:
        return "Doji"
    if abs(body) < (candle_range * 0.3) and lower_shadow > (2 * abs(body)):
        return "Hammer"
    if abs(body) < (candle_range * 0.3) and upper_shadow > (2 * abs(body)):
        return "Inverted Hammer"
    if body > 0 and upper_shadow > 2 * abs(body) and lower_shadow < abs(body):
        return "Shooting Star"
    return "No Clear Pattern"

# Generate analysis for each pair
def analyze_pair(symbol, balance):
    try:
        df = yf.download(symbol, period="30d", interval="1h")
        if df.empty:
            return None
        df = compute_indicators(df)
        last = df.iloc[-1]
        pattern = detect_candlestick_patterns(df)
        # Market flow
        market_flow = "Neutral"
        if pattern in ["Bullish Engulfing", "Hammer"] and last['Close'] > last['EMA20']:
            market_flow = "📈 Uptrend Likely"
        elif pattern in ["Bearish Engulfing", "Shooting Star"] and last['Close'] < last['EMA20']:
            market_flow = "📉 Downtrend Likely"
        elif pattern == "Doji":
            market_flow = "⏸ Sideways / Wait"
        # Simple signal
        signal = "HOLD"
        sl, tp = None, None
        if last['RSI'] < 30:
            signal = "BUY"
            sl = round(last['Close']*0.995,5)
            tp = round(last['Close']*1.01,5)
        elif last['RSI'] > 70:
            signal = "SELL"
            sl = round(last['Close']*1.005,5)
            tp = round(last['Close']*0.99,5)
        return {
            "symbol": symbol,
            "last_price": round(last['Close'],5),
            "pattern": pattern,
            "market_flow": market_flow,
            "signal": signal,
            "stop_loss": sl,
            "take_profit": tp,
            "rsi": round(last['RSI'],2)
        }, df
    except Exception as e:
        return None

# Layout
news_score = get_news_sentiment("forex")
st.sidebar.write(f"📰 News Sentiment Score: {round(news_score,2)}")

for sym in selected_pairs:
    res = analyze_pair(sym, balance)
    if not res: continue
    result, df = res
    with st.container():
        st.subheader(result["symbol"])
        col1, col2 = st.columns([2,1])
        with col1:
            fig = go.Figure(data=[go.Candlestick(
                x=df.index,
                open=df['Open'],
                high=df['High'],
                low=df['Low'],
                close=df['Close'],
                name='market data'
            )])
            fig.update_layout(height=400, margin=dict(l=10,r=10,t=30,b=10))
            st.plotly_chart(fig, use_container_width=True)
        with col2:
            st.markdown(f"**Price:** {result['last_price']}")
            st.markdown(f"**Signal:** {result['signal']}")
            st.markdown(f"**RSI:** {result['rsi']}")
            st.markdown(f"**Stop Loss:** {result['stop_loss']}")
            st.markdown(f"**Take Profit:** {result['take_profit']}")
            st.markdown(f"**Pattern:** {result['pattern']}")
            st.markdown(f"**Market Flow:** {result['market_flow']}")
