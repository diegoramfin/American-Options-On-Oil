"""Pricing settings and the per-quote engine used by scripts/price_history.py.

Main pricer: LSM. Confirmation and implied vol: the binomial tree with the Black-Scholes
control variate. European benchmark: Black-Scholes, which is Black-76 when q = r (options on
futures), and Black-76 without discounting when r = q = 0 (futures-style margined options).
"""

import numpy as np
import pandas as pd
from tqdm import tqdm

from aoo.bs import bs_price
from aoo.dates import trading_years
from aoo.greeks import tree_greeks
from aoo.lsm import lsm_on_paths, lsm_price, simulate_paths
from aoo.tree import implied_vol, tree_price, tree_price_cv
from aoo.vol import TRADING_DAYS

# Quote selection and pricing.
N_STRIKES = 4  # listed strikes kept each side of ATM, per expiry
LSM_PATHS = 100_000  # priced paths per expiry, shared by its strikes; as many again fit exercise
MAX_EXERCISE_DATES = (
    50  # daily exercise up to this cap; beyond it LSM prices a Bermudan
)
MIN_TREE_STEPS = 100  # tree: one step per trading day, at least this many
PRICE_TICK = 0.01  # crude oil options and the ETF options quote in cents
CONFIRM_TOLERANCE = PRICE_TICK  # confirmed when |LSM - tree| <= 2 s.e. + this
MAX_SPREAD = 0.5  # drop ETF quotes whose (ask - bid) / mid exceeds this
BASE_WINDOW = "3m"  # volatility lookback used by the models

# Illustrative at-the-money put (Tree and Monte Carlo sheets).
LATTICE_STEPS = 6  # small enough to read on a sheet
CONVERGENCE_STEPS = tuple(range(10, 301, 10))
BENCHMARK_STEPS = 500
STUDY_PATHS = (1_000, 2_000, 5_000, 10_000, 20_000, 50_000, 100_000)
SHOWN_PATHS = 20

BAR = "{desc} {percentage:3.0f}%|{bar:30}| {n_fmt}/{total_fmt} [{elapsed}<{remaining}]"


def stage(message: str) -> None:
    print(f"\n> {message}", flush=True)


def progress(items=None, desc: str = "", total: int | None = None):
    return tqdm(items, desc=f"  {desc:<30}", total=total, bar_format=BAR)


# ---------------------------------------------------------------- market inputs


def trailing_dividend_yield(
    distributions: pd.DataFrame, as_of, spot: float, lookback_days: int = 365
) -> float:
    """Trailing cash distributions divided by spot; stock splits are not dividends."""
    if spot <= 0:
        raise ValueError("spot must be positive")
    if distributions.empty:
        return 0.0
    required = {"Ex-Date", "Dividend Amount", "Dividend Type"}
    missing = required.difference(distributions.columns)
    if missing:
        raise ValueError(
            f"Distribution data missing columns: {', '.join(sorted(missing))}"
        )

    date = pd.Timestamp(as_of)
    ex_date = pd.to_datetime(distributions["Ex-Date"], errors="coerce")
    amount = pd.to_numeric(distributions["Dividend Amount"], errors="coerce")
    kind = distributions["Dividend Type"].fillna("").astype(str)
    cash = (
        (ex_date > date - pd.Timedelta(days=lookback_days))
        & (ex_date <= date)
        & ~kind.str.contains("split", case=False)
        & amount.gt(0)
    )
    if "Declared Date" in distributions:
        declared = pd.to_datetime(distributions["Declared Date"], errors="coerce")
        cash &= declared.isna() | declared.le(date)
    return float(amount[cash].sum() / spot)


def model_rates(
    kind: str, rate: float, dividend_yield: float, futures_style: bool = False
) -> tuple[float, float]:
    """(r, q) for the stock-form pricers: dS = (r - q) S dt + sigma S dW, discounted at r.

    ETF: the risk-free rate and the cash distribution yield. Option on a futures price: q = r
    makes the futures price a martingale, so the European price is Black-76. Futures-style
    margined option (ICE Brent): no premium changes hands, the option is marked to market
    daily, so nothing is discounted either: r = q = 0. The price is then Black-76 without the
    e^(-rT) factor and early exercise is never worth it (Hull, futures-style options).
    """
    if kind not in ("future", "etf"):
        raise ValueError(f"Unsupported underlying kind: {kind}")
    if futures_style:
        if kind != "future":
            raise ValueError("Only options on futures are futures-style margined")
        return 0.0, 0.0
    return float(rate), float(rate if kind == "future" else dividend_yield)


def rate_on(rates: pd.Series, date: pd.Timestamp) -> float:
    """Rate (percent) on or before date, as a decimal."""
    available = rates.loc[rates.index <= date]
    if available.empty:
        raise ValueError(f"No risk-free rate on or before {date.date()}")
    return float(available.iloc[-1]) / 100


# ---------------------------------------------------------------- quotes


def valid_quotes(chain: pd.DataFrame, underlying_kind: str) -> pd.DataFrame:
    """Add marketReferencePrice and keep usable quotes.

    Futures options: daily settlement (PX_LAST); Bloomberg history has no bid/ask for them.
    ETF options: two-sided bid/ask mid with (ask - bid) / mid <= MAX_SPREAD.
    """
    quotes = chain.copy()
    quotes = quotes.rename(columns={"PX_BID": "bid", "PX_ASK": "ask"})
    for column in ("bid", "ask", "PX_LAST", "IVOL_MID", "VOLUME", "OPEN_INT"):
        quotes[column] = pd.to_numeric(quotes[column], errors="coerce")
    if underlying_kind == "future":
        quotes["marketReferencePrice"] = quotes["PX_LAST"]
        quotes["marketReferenceSource"] = "PX_LAST"
        keep = quotes["marketReferencePrice"].gt(0) & np.isfinite(
            quotes["marketReferencePrice"]
        )
    else:
        quotes["marketReferencePrice"] = (quotes["bid"] + quotes["ask"]) / 2
        quotes["marketReferenceSource"] = "BID_ASK_MID"
        spread = (quotes["ask"] - quotes["bid"]) / quotes["marketReferencePrice"]
        keep = (
            quotes["bid"].gt(0)
            & quotes["ask"].gt(quotes["bid"])
            & spread.le(MAX_SPREAD)
            & np.isfinite(quotes["marketReferencePrice"])
        )
    return quotes.loc[keep].copy()


def tree_steps(T: float) -> int:
    return max(MIN_TREE_STEPS, round(T * TRADING_DAYS))


def exercise_dates(T: float) -> int:
    return int(min(max(1, round(T * TRADING_DAYS)), MAX_EXERCISE_DATES))


def price_group(
    quotes: pd.DataFrame,
    spot: float,
    rate: float,
    model_q: float,
    sigma: float,
    expiry: pd.Timestamp,
    date: pd.Timestamp,
    seed: int,
    q_follows_r: bool = False,
    holidays=(),
    futures_style: bool = False,
) -> pd.DataFrame:
    """Price every quote of one expiry on one underlying and date. One LSM path set is shared
    by all strikes; the tree confirms LSM, gives the implied vol and the Greeks (at sigma).
    rate, model_q: from model_rates. q_follows_r: options on futures (q = r), so rho moves q
    with r. holidays: the exchange's, left out of T. futures_style: nothing is discounted, so
    the price does not depend on the rate (rho = 0)."""
    T = trading_years(date, expiry, holidays)
    if T <= 0:
        return quotes.iloc[0:0].copy()
    n_dates = exercise_dates(T)
    n_steps = tree_steps(T)
    exercise_types = quotes["exerciseType"].dropna().astype(str).str.lower().unique()
    if "european" in exercise_types:
        raise ValueError("You are valuing an European product!")
    if len(exercise_types) != 1 or exercise_types[0] != "american":
        raise ValueError(
            f"Expected American options for {quotes['contractSymbol'].iloc[0]}, "
            f"found {exercise_types.tolist()}"
        )

    paths = simulate_paths(spot, T, rate, sigma, model_q, n_dates, 2 * LSM_PATHS, seed)
    rows = []
    for row in quotes.itertuples(index=False):
        strike = float(row.strike)
        kind = str(row.kind).lower()
        result = lsm_on_paths(paths, spot, strike, T, rate, sigma, model_q, kind)
        tree = tree_price_cv(spot, strike, T, rate, sigma, model_q, n_steps, kind)
        european = bs_price(spot, strike, T, rate, sigma, model_q, kind)
        greeks = tree_greeks(
            spot,
            strike,
            T,
            rate,
            sigma,
            model_q,
            n_steps,
            kind,
            q_follows_r=q_follows_r,
        )
        if futures_style:
            greeks = greeks._replace(rho=0.0)
        implied = implied_vol(
            row.marketReferencePrice, spot, strike, T, rate, model_q, n_steps, kind
        )
        multiplier = float(row.multiplier) if pd.notna(row.multiplier) else 1.0
        rows.append(
            {
                "date": date,
                "expiry": expiry,
                "T": T,
                "kind": kind,
                "strike": strike,
                "underlyingPrice": spot,
                "rate": rate,
                "modelQ": model_q,
                "sigma": sigma,
                "bid": row.bid,
                "ask": row.ask,
                "marketReferencePrice": row.marketReferencePrice,
                "marketReferenceSource": row.marketReferenceSource,
                "marketIV": row.IVOL_MID / 100 if pd.notna(row.IVOL_MID) else np.nan,
                "volume": row.VOLUME,
                "openInterest": row.OPEN_INT,
                "lsm": result.price,
                "lsmSE": result.stderr,
                "treeAmerican": tree,
                "europeanBenchmark": european,
                "modelIV": implied,
                **greeks._asdict(),
                "multiplier": multiplier,
                "lsmPerContract": result.price * multiplier,
                "treePerContract": tree * multiplier,
                "contractSymbol": row.contractSymbol,
                "underlyingTicker": row.underlyingTicker,
                "exerciseType": row.exerciseType,
                "strikeOffset": row.strikeOffset,
            }
        )
    return pd.DataFrame(rows)


def parity_summary(
    quotes: pd.DataFrame, S: float, r: float, q: float = 0.0, tick: float = PRICE_TICK
) -> pd.DataFrame:
    """Per expiry: call/put pairs on the same strike, and how many satisfy the American bounds
    S exp(-qT) - K <= C - P <= S - K exp(-rT) (Hull), widened by one price tick because market
    prices are rounded to it. q = 0 is a non-dividend stock; q = r is an option on a futures
    price; r = q = 0 is a futures-style option, for which the bounds close to C - P = F - K.
    Expects a 'mid' column."""
    calls = quotes[quotes["kind"] == "call"]
    puts = quotes[quotes["kind"] == "put"]
    pairs = calls.merge(puts, on=["expiry", "strike", "T"], suffixes=("_c", "_p"))
    diff = pairs["mid_c"] - pairs["mid_p"]
    lower = S * np.exp(-q * pairs["T"]) - pairs["strike"]
    upper = S - pairs["strike"] * np.exp(-r * pairs["T"])
    pairs["ok"] = (diff >= lower - tick) & (diff <= upper + tick)
    return pairs.groupby("expiry")["ok"].agg(pairs="size", passed="sum").reset_index()


# ---------------------------------------------------------------- illustrative ATM put


def convergence(S, K, T, r, sigma, q: float = 0.0) -> pd.DataFrame:
    """Tree prices as the number of steps grows, against Black-Scholes."""
    steps = CONVERGENCE_STEPS
    table = pd.DataFrame({"n": steps})
    table["tree_am_put"] = [
        tree_price(S, K, T, r, sigma, q, n, "put")
        for n in progress(steps, "Tree convergence")
    ]
    table["tree_eu_call"] = [
        tree_price(S, K, T, r, sigma, q, n, american=False) for n in steps
    ]
    table["bs_call"] = bs_price(S, K, T, r, sigma, q, "call")
    return table


def monte_carlo(S, K, T, r, sigma, exercise_dates: int, q: float = 0.0):
    """LSM put price as the number of paths grows, and a few paths to plot."""
    rows = []
    for n in progress(STUDY_PATHS, "LSM convergence in paths"):
        result = lsm_price(S, K, T, r, sigma, q, exercise_dates, n, "put")
        rows.append((n, result.price, result.stderr))
    lsm = pd.DataFrame(rows, columns=["paths", "price", "stderr"])
    shown = simulate_paths(S, T, r, sigma, q, exercise_dates, SHOWN_PATHS, seed=1)
    times = np.linspace(0.0, T, exercise_dates + 1)
    paths = pd.DataFrame(
        np.column_stack([np.full(SHOWN_PATHS, S), shown]).T, index=times
    )
    paths.columns = range(1, SHOWN_PATHS + 1)
    return lsm, paths
