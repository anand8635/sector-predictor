import numpy as np
import pandas as pd
import streamlit as st
import yfinance as yf
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor

st.set_page_config(page_title="Simple Stock Advisor", page_icon="💷", layout="wide")

# ---------- Stock lists (edit freely) ----------
SECTORS = {
    "Semiconductors": ["NVDA", "AMD", "AVGO", "TSM", "ASML", "QCOM", "MU", "ARM", "INTC"],
    "AI": ["MSFT", "GOOGL", "META", "AMZN", "PLTR"],
    "Quantum computing": ["IONQ", "RGTI", "QBTS", "QUBT", "IBM"],
    "UK Defence": ["BA.L", "RR.L", "QQ.L", "BAB.L", "CHG.L"],
}
FEATS = ["ret5", "ret20", "ret60", "vol20", "lag1", "lag2", "lag3", "dist50"]
TEST_DAYS = 250  # last ~1 year used to test the model


# ---------- Data ----------
@st.cache_data(ttl=3600, show_spinner=False)
def load_prices(tickers: tuple) -> pd.DataFrame:
    px = yf.download(list(tickers), period="8y", auto_adjust=True, progress=False)["Close"]
    if isinstance(px, pd.Series):
        px = px.to_frame(tickers[0])
    return px.dropna(axis=1, how="all")


def make_features(price: pd.Series, h: int) -> pd.DataFrame:
    df = pd.DataFrame({"price": price})
    df["ret"] = df["price"].pct_change(fill_method=None)
    df["ret5"] = df["price"].pct_change(5, fill_method=None)
    df["ret20"] = df["price"].pct_change(20, fill_method=None)
    df["ret60"] = df["price"].pct_change(60, fill_method=None)
    df["vol20"] = df["ret"].rolling(20).std()
    for l in range(1, 4):
        df[f"lag{l}"] = df["ret"].shift(l)
    df["dist50"] = df["price"] / df["price"].rolling(50).mean() - 1
    df["fwd"] = df["price"].shift(-h) / df["price"] - 1  # return over next h days
    df["next_ret"] = df["ret"].shift(-1)
    return df


# ---------- Model (one per stock) ----------
@st.cache_data(show_spinner=False)
def analyse(price: pd.Series, h: int):
    df = make_features(price.dropna(), h).dropna(subset=FEATS)
    if len(df) < TEST_DAYS + 400:
        return None
    latest = df.iloc[[-1]]
    hist = df.dropna(subset=["fwd", "next_ret"]).copy()
    hist["up"] = (hist["fwd"] > 0).astype(int)

    train = hist.iloc[: -TEST_DAYS - h]
    test = hist.iloc[-TEST_DAYS:].copy()

    clf = RandomForestClassifier(n_estimators=200, min_samples_leaf=25, random_state=1, n_jobs=-1)
    clf.fit(train[FEATS], train["up"])
    reg = RandomForestRegressor(n_estimators=200, min_samples_leaf=25, random_state=1, n_jobs=-1)
    reg.fit(train[FEATS], train["fwd"])

    test["prob"] = clf.predict_proba(test[FEATS])[:, 1]
    acc = float(((test["prob"] > 0.5).astype(int) == test["up"]).mean())
    baseline = max(test["up"].mean(), 1 - test["up"].mean())

    p_up = float(clf.predict_proba(latest[FEATS])[0][1])
    exp_ret = float(reg.predict(latest[FEATS])[0])
    move_sd = float(hist["fwd"].tail(500).std())
    price_now = float(latest["price"].iloc[0])

    # Backtest: own the stock on days the model said "up"
    pos = (test["prob"] > 0.5).astype(int)
    trades = pos.diff().abs().fillna(pos.iloc[0])
    strat = pos * test["next_ret"] - trades * 0.001  # 0.1% cost per trade

    return {
        "price": price_now,
        "pred_price": price_now * (1 + exp_ret),
        "low": price_now * (1 + exp_ret - move_sd),
        "high": price_now * (1 + exp_ret + move_sd),
        "p_up": p_up,
        "acc": acc,
        "reliable": acc > baseline,
        "strat": strat,
        "hold": test["next_ret"],
        "as_of": latest.index[-1].date(),
    }


def decide(r) -> str:
    if r["p_up"] >= 0.58 and r["reliable"]:
        return "BUY"
    if r["p_up"] <= 0.42:
        return "SELL / AVOID"
    return "HOLD"


# ---------- UI ----------
st.title("💷 Simple Stock Advisor")
st.caption("Tells you what to buy, hold or avoid, and predicts prices. Educational only – not financial advice.")

with st.sidebar:
    st.header("1. Your money")
    amount = st.number_input("Amount to invest (£)", min_value=100, value=1000, step=100)
    st.header("2. What to look at")
    chosen = st.multiselect("Sectors", list(SECTORS), default=list(SECTORS))
    h = st.select_slider("Look ahead", options=[5, 10, 20], value=10,
                         format_func=lambda d: f"{d} trading days (~{d // 5} week{'s' if d > 5 else ''})")
    st.header("3. Edit stocks (optional)")
    for s in chosen:
        txt = st.text_input(s, ", ".join(SECTORS[s]))
        SECTORS[s] = [t.strip().upper() for t in txt.split(",") if t.strip()]

if not chosen:
    st.info("Pick at least one sector in the menu.")
    st.stop()

ticker_sector = {t: s for s in chosen for t in SECTORS[s]}
with st.spinner("Looking at the market… (first load takes about a minute)"):
    prices = load_prices(tuple(sorted(ticker_sector)))
    results = {}
    for t in prices.columns:
        r = analyse(prices[t], h)
        if r:
            results[t] = r

if not results:
    st.error("No data came back. Check the tickers and try again.")
    st.stop()

# ---------- Plan: split money across BUY stocks ----------
rows = []
for t, r in results.items():
    rows.append({"Stock": t, "Sector": ticker_sector[t], "Action": decide(r), **r})
table = pd.DataFrame(rows)

table["Invest £"] = 0.0
is_buy = table["Action"] == "BUY"
buys = table[is_buy]
if not buys.empty:
    weight = buys["p_up"] - 0.5
    table.loc[is_buy, "Invest £"] = (amount * weight / weight.sum()).round(0)

invested = table["Invest £"].sum()
exp_gain = (table["Invest £"] * (table["pred_price"] / table["price"] - 1)).sum()

st.subheader("Your plan")
c1, c2, c3 = st.columns(3)
c1.metric("Put into stocks", f"£{invested:,.0f}")
c2.metric("Keep as cash", f"£{amount - invested:,.0f}")
c3.metric(f"Predicted gain in {h} days", f"£{exp_gain:,.0f}", f"{exp_gain / amount:+.1%}")
if buys.empty:
    st.info("No strong BUY signals right now – the app suggests keeping your money in cash.")

# ---------- Stock table ----------
icon = {"BUY": "🟢 BUY", "HOLD": "⚪ HOLD", "SELL / AVOID": "🔴 SELL / AVOID"}
show = pd.DataFrame({
    "Stock": table["Stock"],
    "Sector": table["Sector"],
    "Action": table["Action"].map(icon),
    "Invest £": table["Invest £"].map(lambda v: f"£{v:,.0f}" if v else "–"),
    "Price now": table["price"].round(2),
    f"Predicted in {h}d": table["pred_price"].round(2),
    "Likely range": table.apply(lambda r: f"{r['low']:.2f} – {r['high']:.2f}", axis=1),
    "Chance of rise": table["p_up"].map("{:.0%}".format),
    "Model tested OK?": table["reliable"].map({True: "✅", False: "❌"}),
}).iloc[table["p_up"].argsort()[::-1]]
st.subheader("Every stock")
st.dataframe(show.set_index("Stock"), use_container_width=True)
st.caption("UK stocks (.L) are priced in pence, others in US$. "
           "'Model tested OK?' = the model beat simple guessing over the last year; BUY needs ✅.")

# ---------- Backtest ----------
st.subheader(f"What if you'd followed the app for the last year with £{amount:,.0f}?")
strat = pd.concat([r["strat"] for r in results.values()], axis=1).mean(axis=1)
hold = pd.concat([r["hold"] for r in results.values()], axis=1).mean(axis=1)
curve = pd.DataFrame({
    "Following the app": amount * (1 + strat.fillna(0)).cumprod(),
    "Just buying & holding all": amount * (1 + hold.fillna(0)).cumprod(),
})
st.line_chart(curve)
end = curve.iloc[-1]
st.write(f"**Following the app:** £{end.iloc[0]:,.0f}  ·  **Buy & hold:** £{end.iloc[1]:,.0f}")

# ---------- Price chart ----------
st.subheader("Price chart")
pick = st.selectbox("Choose a stock", sorted(results))
st.line_chart(prices[pick].dropna().tail(500))

st.divider()
st.caption(f"Data as of {max(r['as_of'] for r in results.values())}. Predictions are estimates from past prices "
           "only – news, earnings and wars can move prices far outside the range. You can lose money.")
