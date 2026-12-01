"""Extra objective: a volatility-managed long position in AAPL.

Rule (fixed before any 2024 data was used; its one constant comes from 2005-2018 only):
    position at the close of day d = min(1, TARGET / realized volatility of the last 20 daily returns up to d)
TARGET is the median 20-day realized volatility of AAPL over 2005-2018. Positions stay in [0, 1]: no leverage, no shorts.

The backtest mirrors the given evaluate_strategy convention: decision at the close of day d earns day d+1;
5 bp per unit of equity traded; day return = (Close * Factor + Div) / previous Close - 1; first day enters from flat.

metric_test() is called with no arguments from the folder that holds Data/ and needs only numpy and pandas.
"""
import pathlib
import numpy as np
import pandas as pd

COST_BP = 5.0               # same trading cost as the given evaluate_strategy
VOL_WINDOW = 20             # trading days in the realized-volatility estimate
TRAIN_END = "2018-12-31"    # the target volatility is computed from data up to here only
FILTER_QUANTILE = 0.8       # secondary rule B only: go flat above this training quantile of volatility
ANNUAL = np.sqrt(252)


def daily_returns(frame):
    """Event-aware simple return, the assignment's formula, indexed by date."""
    d = frame.sort_values("Dt").set_index("Dt")
    return (d["Close"] * d["Factor"] + d["Div"]) / d["Close"].shift(1) - 1


def realized_vol(returns):
    """Annualized standard deviation of the last VOL_WINDOW returns, using returns up to and including each day."""
    return returns.rolling(VOL_WINDOW, min_periods=VOL_WINDOW).std() * ANNUAL


def target_vol(train_frame):
    """The rule's single constant: median realized volatility over the training years only."""
    vol = realized_vol(daily_returns(train_frame))
    return float(vol.loc[:TRAIN_END].median())


def vol_managed_positions(frame, target):
    """Primary rule A. Position decided at each close, in [0, 1]; flat while volatility is undefined."""
    vol = realized_vol(daily_returns(frame))
    return (target / vol).clip(upper=1.0).fillna(0.0)


def vol_filter_positions(frame, threshold):
    """Secondary rule B: fully long, but flat whenever realized volatility is above `threshold`."""
    vol = realized_vol(daily_returns(frame))
    return (vol <= threshold).astype(float).where(vol.notna(), 0.0)


def backtest(positions, returns, calendar, cost_bp=COST_BP):
    """Net daily returns over `calendar`, with evaluate_strategy's conventions (one-day lag, costs, enter from flat)."""
    held = positions.reindex(calendar).fillna(0.0).shift(1).fillna(0.0)
    r = returns.reindex(calendar).fillna(0.0)
    turnover = held.diff().abs()
    turnover.iloc[0] = abs(held.iloc[0])
    return held * r - turnover * cost_bp / 1e4


def sharpe(net):
    sd = net.std()
    return float(net.mean() / sd * ANNUAL) if sd > 0 else 0.0


def sharpe_difference_ci(net_model, net_base, block=20, repeats=2000, seed=101):
    """Paired circular block bootstrap of Sharpe(model) - Sharpe(baseline); days are resampled together."""
    a, b = np.asarray(net_model), np.asarray(net_base)
    n = len(a); block = min(block, n)
    rng = np.random.default_rng(seed)
    diffs = []
    for _ in range(repeats):
        starts = rng.integers(0, n, int(np.ceil(n / block)))
        idx = ((starts[:, None] + np.arange(block)) % n).ravel()[:n]
        sa, sb = a[idx].std(), b[idx].std()
        diffs.append((a[idx].mean() / sa - b[idx].mean() / sb) * ANNUAL if sa > 0 and sb > 0 else 0.0)
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    return float(lo), float(hi)


def load(data_dir="Data", ticker="AAPL"):
    base = pathlib.Path(data_dir)
    train = pd.read_csv(base / "train" / f"{ticker}.csv", parse_dates=["Dt"])
    sample = pd.read_csv(base / "sample" / f"{ticker}.csv", parse_dates=["Dt"])
    return train, sample


def positions_for_test(train, sample):
    """Rule A decisions for the test year: from the last 2023 close (to earn the first 2024 day) to the end of 2024."""
    history = pd.concat([train, sample], ignore_index=True)
    pos = vol_managed_positions(history, target_vol(train))
    first = train.Dt.max()
    return pos.loc[first:]


def metric_test():
    """New metric on the 2024 sample year: annualized Sharpe of rule A vs buy-and-hold AAPL, with a paired CI."""
    train, sample = load()
    calendar = pd.DatetimeIndex(sample.sort_values("Dt").Dt)
    sample_returns = daily_returns(sample)                 # sample-only prices, exactly as evaluate_strategy(prices=sample)
    pos = positions_for_test(train, sample)
    net_model = backtest(pos, sample_returns, calendar)
    net_base = backtest(pd.Series(1.0, index=pos.index), sample_returns, calendar)
    lo, hi = sharpe_difference_ci(net_model, net_base)
    return dict(model=sharpe(net_model), baseline=sharpe(net_base), n=int(len(calendar)),
                higher_is_better=True, ci_low=lo, ci_high=hi)
