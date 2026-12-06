from pathlib import Path

import pandas as pd
import streamlit as st
import yfinance as yf
from xgboost import XGBClassifier


ROOT = Path(__file__).resolve().parent
WIKI_PATH = ROOT / "wikipedia_edits.csv"
MARKET_TIMEZONE = "Asia/Kolkata"
BASE_PREDICTORS = [
    "close",
    "volume",
    "open",
    "high",
    "low",
    "edit_count",
    "sentiment",
    "neg_sentiment",
]
HORIZONS = (2, 7, 60, 365)


@st.cache_data(ttl=1800)
def load_wikipedia_edits() -> pd.DataFrame:
    if not WIKI_PATH.is_file():
        raise FileNotFoundError(f"Dataset not found: {WIKI_PATH}")

    edits = pd.read_csv(WIKI_PATH, index_col=0, parse_dates=True)
    required = {"edit_count", "sentiment", "neg_sentiment"}
    missing = required.difference(edits.columns)
    if missing:
        raise ValueError(f"Wikipedia dataset is missing columns: {', '.join(sorted(missing))}")

    edits.index = pd.to_datetime(edits.index).normalize()
    return edits


@st.cache_data(ttl=300)
def load_bitcoin_prices() -> pd.DataFrame:
    prices = yf.Ticker("BTC-USD").history(period="max", auto_adjust=False)
    if prices.empty:
        raise RuntimeError("Yahoo Finance returned no Bitcoin price history.")

    if isinstance(prices.columns, pd.MultiIndex):
        prices.columns = prices.columns.get_level_values(0)
    prices = prices.loc[:, ~prices.columns.duplicated()]
    prices = prices.drop(columns=["Dividends", "Stock Splits"], errors="ignore")
    prices.columns = [str(column).lower() for column in prices.columns]

    required = {"close", "volume", "open", "high", "low"}
    missing = required.difference(prices.columns)
    if missing:
        raise ValueError(f"Yahoo Finance data is missing columns: {', '.join(sorted(missing))}")

    if prices.index.tz is not None:
        prices.index = prices.index.tz_convert(MARKET_TIMEZONE).tz_localize(None)
    prices.index = pd.to_datetime(prices.index).normalize()
    return prices


def load_live_bitcoin_quote() -> tuple[pd.DataFrame, pd.Timestamp]:
    quote = yf.Ticker("BTC-USD").history(
        period="1d", interval="1m", auto_adjust=False
    )
    if quote.empty or "Close" not in quote.columns:
        raise RuntimeError("Yahoo Finance returned no live Bitcoin quote.")

    quote = quote.loc[quote["Close"].notna()].copy()
    if quote.empty:
        raise RuntimeError("Yahoo Finance returned no valid live Bitcoin price.")

    if quote.index.tz is None:
        quote.index = quote.index.tz_localize("UTC")
    quote.index = quote.index.tz_convert(MARKET_TIMEZONE)
    quote.columns = [str(column).lower() for column in quote.columns]
    return quote, pd.Timestamp(quote.index[-1])


def add_live_market_bar(
    prices: pd.DataFrame, quote: pd.DataFrame, quote_time: pd.Timestamp
) -> pd.DataFrame:
    data = prices.copy()
    quote_day = quote_time.tz_localize(None).normalize()
    current_minutes = quote.loc[
        quote.index.normalize() == quote_day.tz_localize(MARKET_TIMEZONE)
    ]
    if current_minutes.empty:
        raise RuntimeError("Yahoo Finance returned no quote for the current market day.")

    latest = current_minutes.iloc[-1]
    price = float(latest["close"])
    high = current_minutes["high"].max()
    low = current_minutes["low"].min()
    volume = current_minutes["volume"].sum(min_count=1)
    if pd.isna(volume) or volume <= 0:
        recent_volumes = data.loc[data["volume"] > 0, "volume"]
        volume = recent_volumes.iloc[-1] if not recent_volumes.empty else 0

    bar = {
        "open": float(current_minutes["open"].dropna().iloc[0])
        if current_minutes["open"].notna().any()
        else price,
        "high": float(high) if pd.notna(high) else price,
        "low": float(low) if pd.notna(low) else price,
        "close": price,
        "volume": volume,
    }

    if quote_day in data.index:
        data.loc[quote_day, "close"] = price
        data.loc[quote_day, "high"] = max(
            data.loc[quote_day, "high"], bar["high"]
        )
        data.loc[quote_day, "low"] = min(data.loc[quote_day, "low"], bar["low"])
        if pd.notna(volume) and volume > 0:
            data.loc[quote_day, "volume"] = bar["volume"]
    else:
        data.loc[quote_day, list(bar)] = list(bar.values())

    return data.sort_index()


def build_features(data: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    data = data.copy()
    data["tomorrow"] = data["close"].shift(-1)
    data["target"] = (data["tomorrow"] > data["close"]).astype("int8")

    predictors = BASE_PREDICTORS.copy()
    for horizon in HORIZONS:
        averages = data.rolling(horizon, min_periods=1).mean()
        ratio_column = f"close_ratio_{horizon}"
        edit_column = f"edit_{horizon}"
        trend_column = f"trend_{horizon}"

        data[ratio_column] = data["close"] / averages["close"]
        data[edit_column] = averages["edit_count"]
        data[trend_column] = data["target"].rolling(
            horizon, closed="left", min_periods=1
        ).mean()
        predictors.extend([ratio_column, trend_column, edit_column])

    return data, predictors


def get_forecast() -> tuple[
    pd.DataFrame, pd.Timestamp, float, pd.Timestamp, str, float
]:
    edits = load_wikipedia_edits()
    prices = load_bitcoin_prices()
    quote, quote_time = load_live_bitcoin_quote()
    prices = add_live_market_bar(prices, quote, quote_time)
    data = prices.join(edits, how="left").sort_index()
    data[["edit_count", "sentiment", "neg_sentiment"]] = data[
        ["edit_count", "sentiment", "neg_sentiment"]
    ].fillna(0)

    if len(data) < max(HORIZONS) + 2:
        raise RuntimeError(
            "There is not enough overlapping Bitcoin and Wikipedia data to train the model."
        )

    featured, predictors = build_features(data)
    training = featured.iloc[:-1].dropna(subset=predictors + ["target"])
    latest = featured.iloc[[-1]]
    if training.empty or latest[predictors].isna().any().any():
        raise RuntimeError("The latest merged data is incomplete; the model cannot forecast.")

    model = XGBClassifier(random_state=1, learning_rate=0.1, n_estimators=200)
    model.fit(training[predictors], training["target"])

    probabilities = model.predict_proba(latest[predictors])[0]
    positive_index = list(model.classes_).index(1)
    up_probability = float(probabilities[positive_index])
    direction = "UP" if up_probability >= 0.5 else "DOWN"
    confidence = up_probability if direction == "UP" else 1 - up_probability
    target_date = data.index[-1] + pd.Timedelta(days=1)
    return (
        data,
        target_date,
        float(data["close"].iloc[-1]),
        quote_time,
        direction,
        confidence,
    )


st.set_page_config(page_title="Bitcoin Trend Forecast", page_icon="₿", layout="wide")
st.title("Bitcoin trend forecast")
st.caption(
    "A machine-learning estimate of the next daily direction using Bitcoin prices "
    "and Wikipedia edit sentiment. This is educational, not financial advice."
)

if st.button("Refresh market data"):
    st.cache_data.clear()
    st.rerun()

with st.spinner("Loading data and training the model..."):
    data, target_date, current_price, quote_time, direction, confidence = get_forecast()

price_column, forecast_column, confidence_column = st.columns(3)
price_column.metric("Live BTC price", f"${current_price:,.2f}")
forecast_column.metric("Next-day direction", direction)
confidence_column.metric("Model confidence", f"{confidence:.1%}")

st.caption(f"Last updated: {quote_time:%Y-%m-%d %H:%M %Z}")
st.caption(f"Prediction for: {target_date:%Y-%m-%d}")
st.subheader("Bitcoin closing price")
st.line_chart(data["close"].tail(365))
st.caption(
    "Confidence is the model's probability for its selected direction, not a guarantee "
    "of future performance."
)
