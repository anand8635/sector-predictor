import numpy as np
import pandas as pd
import streamlit as st
import yfinance as yf
from sklearn.ensemble import RandomForestClassifier

st.set_page_config(page_title="Sector Predictor", page_icon="📈", layout="wide")

DEFAULT_BASKETS = {
    "Semis (Nasdaq)": ["NVDA", "AMD", "AVGO", "QCOM", "INTC", "MU", "AMAT", "LRCX", "ASML", "ARM"],
    "UK Defence": ["BA.L", "RR.L", "QQ.L", "BAB.L", "CHG.L"],
    "UK Semis": ["IQE.L", "RPI.L"],
}
FEATS = ["ret5", "ret20", "vol20", "lag1", "lag2", "lag3", "lag4", "lag5"]


# ---------- Data ----------
@st.cache_data(ttl=3600, show_spinner=False)
def load_prices(tickers: tuple, years: int) -> pd.DataFrame:
    px = yf.download(list(tickers), period=f"{years}y", auto_adjust=True, progress=False)["Close"]
    if isinstance(px, pd.Series):
        px = px.to_frame(tickers[0])
    return px.dropna(axis=1, how="all")


def basket_returns(px: pd.DataFrame) -> pd.Series:
    return px.pct_change(fill_method=None).mean(axis=1).dropna()


def make_features(r: pd.Series, h: int) -> pd.DataFrame:
    df = pd.DataFrame({"ret": r})
    df["ret5"] = df["ret"].rolling(5).sum()
    df["ret20"] = df["ret"].rolling(20).sum()
    df["vol20"] = df["ret"].rolling(20).std()
    for l in range(1, 6):
        df[f"lag{l}"] = df["ret"].shift(l)
    df["fwd"] = df["ret"].rolling(h).sum().shift(-h)  # return over next h days
    df["next_ret"] = df["ret"].shift(-1)  # tomorrow's return (for backtest)
    return df


# ---------- Model ----------
@st.cache_data(show_spinner=False)
def run_model(r: pd.Series, h: int, test_days: int, cost_bps: float):
    df = make_features(r, h).dropna(subset=FEATS)
    latest = df.iloc[[-1]]
    hist = df.dropna(subset=["fwd", "next_ret"]).copy()
    hist["target"] = (hist["fwd"] > 0).astype(int)
    if len(hist) < test_days + 300:
        return None

    train = hist.iloc[: -test_days - h]  # gap of h days so test answers don't leak into training
    test = hist.iloc[-test_days:].copy()

    m = RandomForestClassifier(n_estimators=300, min_samples_leaf=20, random_state=1, n_jobs=-1)
    m.fit(train[FEATS], train["target"])

    test["prob"] = m.predict_proba(test[FEATS])[:, 1]
    acc = float(((test["prob"] > 0.5).astype(int) == test["target"]).mean())
    up_share = float(test["target"].mean())
    baseline = max(up_share, 1 - up_share)

    # Simple backtest: hold the basket when model says "up", else cash
    pos = (test["prob"] > 0.5).astype(int)
    trades = pos.diff().abs().fillna(pos.iloc[0])
    strat = pos * test["next_ret"] - trades * cost_bps / 10_000
    equity = pd.DataFrame({
        "Model strategy": (1 + strat).cumprod(),
        "Buy & hold": (1 + test["next_ret"]).cumprod(),
    })

    return {
        "prob_now": float(m.predict_proba(latest[FEATS])[0][1]),
        "acc": acc,
        "baseline": baseline,
        "equity": equity,
        "importance": pd.Series(m.feature_importances_, index=FEATS).sort_values(ascending=False),
        "as_of": latest.index[-1].date(),
    }


def signal(p: float) -> str:
    if p >= 0.6:
        return "🟢 Bullish"
    if p <= 0.4:
        return "🔴 Bearish"
    return "⚪ Neutral"


# ---------- UI ----------
st.title("📈 Sector Basket Predictor")
st.caption("Equal-weight baskets · Random-forest model · Educational only, not financial advice.")

with st.sidebar:
    st.header("Settings")
    years = st.slider("Years of history", 3, 20, 10)
    horizon = st.selectbox("Predict direction over next (trading days)", [1, 5, 10, 20], index=1)
    test_days = st.slider("Test period (trading days)", 120, 500, 250, step=10)
    cost_bps = st.slider("Trading cost per switch (bps)", 0, 50, 10)
    st.subheader("Baskets (comma-separated tickers)")
    baskets = {}
    for name, tickers in DEFAULT_BASKETS.items():
        txt = st.text_input(name, ", ".join(tickers))
        lst = tuple(t.strip().upper() for t in txt.split(",") if t.strip())
        if lst:
            baskets[name] = lst
    extra_name = st.text_input("Add your own basket – name", "")
    extra_tickers = st.text_input("Add your own basket – tickers", "")
    if extra_name and extra_tickers:
        baskets[extra_name] = tuple(t.strip().upper() for t in extra_tickers.split(",") if t.strip())

results, prices = {}, {}
with st.spinner("Downloading prices and training models…"):
    for name, tickers in baskets.items():
        try:
            px = load_prices(tickers, years)
        except Exception as e:
            st.warning(f"{name}: download failed ({e})")
            continue
        if px.empty:
            st.warning(f"{name}: no price data for any ticker.")
            continue
        prices[name] = px
        results[name] = run_model(basket_returns(px), horizon, test_days, cost_bps)

# Overview table
rows = []
for name, res in results.items():
    if res is None:
        continue
    eq = res["equity"].iloc[-1]
    rows.append({
        "Basket": name,
        f"P(up, next {horizon}d)": f"{res['prob_now']:.0%}",
        "Signal": signal(res["prob_now"]),
        "Test accuracy": f"{res['acc']:.1%}",
        "Baseline": f"{res['baseline']:.1%}",
        "Beats baseline?": "✅" if res["acc"] > res["baseline"] else "❌",
        "Strategy return": f"{eq['Model strategy'] - 1:+.1%}",
        "Buy & hold": f"{eq['Buy & hold'] - 1:+.1%}",
    })
if rows:
    st.subheader("Overview")
    st.dataframe(pd.DataFrame(rows).set_index("Basket"), use_container_width=True)
else:
    st.error("No results – check your tickers.")

# Detail tabs
names = [n for n in results if results[n] is not None]
if names:
    for tab, name in zip(st.tabs(names), names):
        res, px = results[name], prices[name]
        with tab:
            c1, c2, c3 = st.columns(3)
            c1.metric(f"P(up, next {horizon} days)", f"{res['prob_now']:.0%}", signal(res["prob_now"]))
            c2.metric("Test accuracy", f"{res['acc']:.1%}", f"{(res['acc'] - res['baseline']) * 100:+.1f} pts vs baseline")
            c3.metric("Data as of", str(res["as_of"]))

            st.markdown("**Basket value (start = 100)**")
            st.line_chart((1 + basket_returns(px)).cumprod() * 100)

            st.markdown(f"**Backtest over last {test_days} trading days** (cost {cost_bps} bps per switch)")
            st.line_chart(res["equity"])

            col_a, col_b = st.columns(2)
            with col_a:
                st.markdown("**What the model relies on**")
                st.bar_chart(res["importance"])
            with col_b:
                st.markdown("**Tickers used**")
                st.write(", ".join(px.columns))
                missing = set(baskets[name]) - set(px.columns)
                if missing:
                    st.caption("No data for: " + ", ".join(sorted(missing)))

st.divider()
st.caption(
    "Accuracy only matters if it beats the baseline (always guessing the most common outcome). "
    "Past performance does not predict future results."
)
