"""Price one day of near-ATM option quotes from a Bloomberg history folder, offline, and
backtest a delta hedge of a short at-the-money put on the nearest expiry over the whole window.

Reads data/bloomberg/<start>_<end>/ only (default: the latest window), which
scripts/bloomberg_pull.py writes. For each of WTI, BRENT, USO and BNO it prices the quotes
within ATM +/- N_STRIKES strikes on one valuation date (--val-date, default: the first trading
date in the product's option data), with Greeks, and builds the illustrative ATM put on that
same date. The hedge backtest (src/aoo/hedge.py) runs over every day of the window. It writes
reports/<start>_<end>/<PRODUCT>_pricing.xlsx with eight sheets: Inputs, Quotes, Smile, Surface,
Hedge, Tree, Monte Carlo, Validation; and the terminal output to reports/<start>_<end>/run_*.log.

Usage: python scripts/price_history.py [FOLDER] [--only WTI BNO] [--val-date YYYY-MM-DD]
"""

import argparse
import sys
import time
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from aoo.bbg import UNDERLYINGS, near_atm  # noqa: E402
from aoo.bs import bs_price  # noqa: E402
from aoo.data import load_history  # noqa: E402
from aoo.dates import exchange_holidays  # noqa: E402
from aoo.hedge import backtest  # noqa: E402
from aoo.pricing import (  # noqa: E402
    BASE_WINDOW,
    BENCHMARK_STEPS,
    CONFIRM_TOLERANCE,
    LATTICE_STEPS,
    LSM_PATHS,
    MAX_EXERCISE_DATES,
    MAX_SPREAD,
    MIN_TREE_STEPS,
    N_STRIKES,
    convergence,
    exercise_dates,
    model_rates,
    monte_carlo,
    parity_summary,
    price_group,
    rate_on,
    stage,
    trailing_dividend_yield,
    valid_quotes,
)
from aoo.report import DayRun, HistoryRun, Underlying, contract_label, write_report  # noqa: E402
from aoo.tree import tree_lattice, tree_price  # noqa: E402
from aoo.validation import dividend_call_lattice, validation_sections  # noqa: E402
from aoo.vol import TRADING_DAYS, WINDOWS, hist_vol  # noqa: E402

SURFACE_POINTS = 9  # K/S grid points for the fitted surface
DESCRIPTIONS = {
    "WTI": "NYMEX WTI crude oil futures options (CL)",
    "BRENT": "ICE Brent crude oil futures options (CO)",
    "USO": "United States Oil Fund (USO) ETF options",
    "BNO": "United States Brent Oil Fund (BNO) ETF options",
}
MODELS = {
    "future": "American LSM/CRR; Black-76 control",
    "etf": "American dividend-adjusted LSM/CRR",
    "futures-style": "futures-style margined: LSM/CRR undiscounted (r = q = 0); Black-76 control",
}


class _Tee:
    def __init__(self, *streams):
        self.streams = streams

    def write(self, data: str) -> int:
        for s in self.streams:
            s.write(data)
        return len(data)

    def flush(self) -> None:
        for s in self.streams:
            s.flush()


@contextmanager
def tee_stdout(log_path: Path):
    """Redirect stdout to both the console and a log file at log_path."""
    log_path.parent.mkdir(parents=True, exist_ok=True)
    orig_stdout = sys.stdout
    start = time.perf_counter()
    with log_path.open("a", encoding="utf-8") as f:
        f.write(f"=== Run started {datetime.now().isoformat(timespec='seconds')} ===\n")
        f.write(f"Command: {' '.join(sys.argv)}\n")
        sys.stdout = _Tee(orig_stdout, f)
        try:
            yield log_path
        finally:
            print(f"Wall time: {time.perf_counter() - start:.2f}s")
            sys.stdout.flush()
            sys.stdout = orig_stdout


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "folder", nargs="?", help="data/bloomberg/<start>_<end> name (default: latest)"
    )
    parser.add_argument(
        "--only", nargs="+", choices=list(UNDERLYINGS), default=list(UNDERLYINGS),
        help="products to price (default: all four)",
    )  # fmt: skip
    parser.add_argument(
        "--val-date", type=pd.Timestamp, metavar="YYYY-MM-DD",
        help="valuation date for Inputs, Quotes, Smile, Surface, Tree and Monte Carlo "
        "(default: the first trading date in each product's option data); the Hedge sheet "
        "always spans the whole window",
    )  # fmt: skip
    return parser.parse_args()


def valuation_date(
    frame: pd.DataFrame, product: str, requested: pd.Timestamp | None
) -> pd.Timestamp:
    """The requested date, or the first trading date in frame; it must have quotes in frame."""
    dates = pd.DatetimeIndex(frame["date"].unique()).sort_values()
    if requested is None:
        return dates[0]
    requested = pd.Timestamp(requested).normalize()
    if requested not in dates:
        available = ", ".join(f"{d:%Y-%m-%d}" for d in dates)
        raise ValueError(
            f"--val-date {requested:%Y-%m-%d} is not in {product}'s option data "
            f"(available: {available})"
        )
    return requested


def security_for(product: str, underlying: str) -> str:
    """Bloomberg security of an option's underlying: 'CLF7' → 'CLF7 Comdty', or the ETF."""
    if UNDERLYINGS[product]["kind"] == "future":
        return f"{underlying.strip()} Comdty"
    return UNDERLYINGS[product]["ticker"]


def target_contracts(
    options: pd.DataFrame, product: str, expiry_months
) -> pd.DataFrame:
    """Quotes in the target expiry months, tagged with their underlying security."""
    frame = options[
        options["expiry"].dt.strftime("%Y-%m").isin(set(expiry_months))
    ].copy()
    if frame.empty:
        raise ValueError(f"No target-expiry contracts found for {product}")
    frame["underlyingSecurity"] = frame["underlyingTicker"].map(
        lambda t: security_for(product, t)
    )
    return frame


def volatilities(close: pd.Series) -> dict[str, tuple[float, float] | None]:
    """Window -> (sigma, s.e.). None when the history is shorter than the window."""
    n_returns = len(close) - 1
    return {
        w: hist_vol(close, n) if n_returns >= n else None for w, n in WINDOWS.items()
    }


def surface_fit_overlap(
    smile_quotes: pd.DataFrame, points: int = SURFACE_POINTS
) -> pd.DataFrame:
    """Implied vol interpolated linearly in K / S, on a grid that every expiry's smile covers.

    K / S uses each row's own underlying. There is no extrapolation: the grid runs from the
    largest per-expiry minimum to the smallest per-expiry maximum. The result is empty when
    fewer than two expiries have a smile, or when their ranges do not overlap.
    """
    smiles = {}
    for expiry, group in smile_quotes.groupby("expiry"):
        group = group.sort_values("strike")
        moneyness = (group["strike"] / group["underlyingPrice"]).to_numpy()
        if len(moneyness) >= 2:
            smiles[expiry] = (moneyness, group["modelIV"].to_numpy())
    if len(smiles) < 2:
        return pd.DataFrame()
    lo = max(m[0] for m, _ in smiles.values())
    hi = min(m[-1] for m, _ in smiles.values())
    if hi <= lo:
        return pd.DataFrame()
    grid = np.linspace(lo, hi, points)
    fit = pd.DataFrame(
        {e: np.interp(grid, m, iv) for e, (m, iv) in smiles.items()}, index=grid
    )
    fit.index = np.round(fit.index, 4)
    return fit


def day_parity(quotes: pd.DataFrame, rate: float, q: float) -> pd.DataFrame:
    """Put-call bounds per expiry, each against its own underlying."""
    tables = []
    for _, group in quotes.groupby("expiry"):
        spot = float(group["underlyingPrice"].iloc[0])
        priced = group.rename(columns={"marketReferencePrice": "mid"})
        tables.append(parity_summary(priced, spot, rate, q))
    if not tables:
        return pd.DataFrame(columns=["expiry", "pairs", "passed"])
    return pd.concat(tables, ignore_index=True)


def price_day(
    product: str,
    date: pd.Timestamp,
    frame: pd.DataFrame,
    closes: dict[str, pd.Series],
    rates: pd.Series,
    distributions: pd.DataFrame | None,
    seed: int,
) -> DayRun:
    """Price one day's near-ATM quotes for one product."""
    spec = UNDERLYINGS[product]
    kind, futures_style = spec["kind"], spec["futures_style"]
    holidays = exchange_holidays(spec["calendar"], date, frame["expiry"].max())
    rate = rate_on(rates, date)
    underlyings: dict[str, Underlying] = {}
    priced, n_near = [], 0
    cash_yield = 0.0
    model_r, model_q = model_rates(kind, rate, cash_yield, futures_style)
    for i, ((security, expiry), group) in enumerate(
        frame.groupby(["underlyingSecurity", "expiry"], sort=True)
    ):
        expiry = pd.Timestamp(expiry)
        if security not in closes:
            raise ValueError(f"No closes for {security} in history/{product}.csv")
        close = closes[security].loc[lambda s: s.index <= date].dropna()
        if date not in close.index:
            raise ValueError(f"Missing {security} close on {date.date()}")
        spot = float(close.loc[date])
        if security not in underlyings:
            vols = volatilities(close)
            if vols[BASE_WINDOW] is None:
                raise ValueError(
                    f"Not enough history for {BASE_WINDOW} volatility of {security}"
                )
            underlyings[security] = Underlying(security, [], spot, vols, close.index[0])
        underlyings[security].expiries.append(expiry)
        sigma = underlyings[security].vols[BASE_WINDOW][0]
        if kind == "etf":
            cash_yield = trailing_dividend_yield(distributions, date, spot)
        model_r, model_q = model_rates(kind, rate, cash_yield, futures_style)

        group = group.assign(underlyingPrice=spot)
        strikes = np.sort(
            pd.to_numeric(group["strike"], errors="coerce").dropna().unique()
        )
        atm = int(np.abs(strikes - spot).argmin())
        position = {float(k): j for j, k in enumerate(strikes)}
        selected = near_atm(group, N_STRIKES)
        selected["strikeOffset"] = selected["strike"].map(
            lambda k: position[float(k)] - atm
        )
        n_near += len(selected)
        quotes = valid_quotes(selected, kind)
        if quotes.empty:
            continue
        result = price_group(
            quotes, spot, model_r, model_q, sigma, expiry, date, seed + i, kind == "future",
            holidays, futures_style,
        )  # fmt: skip
        result["underlyingSecurity"] = security
        priced.append(result)

    quotes = (
        pd.concat(priced, ignore_index=True)
        .sort_values(["expiry", "kind", "strike"])
        .reset_index(drop=True)
    )
    # Out of the money: calls at or above the underlying, puts below. These define the smile.
    quotes["otm"] = np.where(
        quotes["kind"] == "call",
        quotes["strike"] >= quotes["underlyingPrice"],
        quotes["strike"] < quotes["underlyingPrice"],
    )
    smile = quotes[quotes["otm"] & quotes["modelIV"].notna()].sort_values(
        ["expiry", "strike"]
    )
    return DayRun(
        val_date=date,
        rate=rate,
        model_rate=model_r,
        cash_yield=cash_yield,
        q=model_q,
        underlyings=list(underlyings.values()),
        n_rows=len(frame),
        n_near_atm=n_near,
        quotes=quotes,
        smile_quotes=smile,
        surface_fit=surface_fit_overlap(smile),
        parity=day_parity(quotes, model_r, model_q),
    )


def illustrative_put(day: DayRun, kind: str, futures_style: bool) -> dict:
    """ATM put on the expiry nearest one month, on day.val_date: lattice, convergence and LSM
    study inputs."""
    quotes = day.quotes
    T = float(min(quotes["T"].unique(), key=lambda t: abs(t - 21 / TRADING_DAYS)))
    group = quotes[quotes["T"] == T]
    security = group["underlyingSecurity"].iloc[0]
    S, sigma = float(group["underlyingPrice"].iloc[0]), float(group["sigma"].iloc[0])
    K = float(min(group["strike"].unique(), key=lambda k: abs(k - S)))
    r, q = day.model_rate, day.q
    dates = exercise_dates(T)
    lsm, sample_paths = monte_carlo(S, K, T, r, sigma, dates, q)
    european = "Black-76, European" if kind == "future" else "Black-Scholes, European"
    if futures_style:
        european = "Black-76 undiscounted (futures-style), European"
    name = security.replace(" Comdty", "").replace(" US Equity", "")
    label = contract_label(security, day.val_date)
    return {
        "illustrative_date": day.val_date,
        "underlying_name": name,
        "contract": f"ATM put on {label}, {day.val_date:%Y-%m-%d}: K = {K:g}, T = {T:.3f} years, "
        f"σ = {sigma:.2%}, q = {q:.2%}",
        "strike": K,
        "lattice": tree_lattice(S, K, T, r, sigma, q, LATTICE_STEPS, "put"),
        "convergence": convergence(S, K, T, r, sigma, q),
        "benchmarks": [
            (
                f"Binomial tree, American ({BENCHMARK_STEPS} time steps)",
                tree_price(S, K, T, r, sigma, q, BENCHMARK_STEPS, "put"),
            ),
            (european, bs_price(S, K, T, r, sigma, q, "put")),
        ],  # fmt: skip
        "lsm": lsm,
        "exercise_dates": dates,
        "sample_paths": sample_paths,
    }


def main() -> None:
    args = parse_args()
    data = load_history(args.folder)
    folder, meta = data["folder"], data["meta"]
    start, end = pd.Timestamp(meta["start"]), pd.Timestamp(meta["end"])
    where = f"data/bloomberg/{folder.name}"
    sources = {
        "rate": f"USGG3M Index close on or before the valuation date / 100, Bloomberg "
        f"({where}/rate.csv)",
        "dividends": f"Trailing 12-month cash distributions, Bloomberg DVD_HIST_ALL; splits "
        f"excluded ({where}/dividends)",
    }
    reports = ROOT / "reports" / folder.name
    reports.mkdir(parents=True, exist_ok=True)

    log_file = reports / f"run_{datetime.now():%Y%m%d_%H%M%S}.log"

    with tee_stdout(log_file):
        written, hedges = [], {}
        for p_index, product in enumerate(UNDERLYINGS):
            if product not in args.only:
                continue
            kind, futures_style = (
                UNDERLYINGS[product]["kind"],
                UNDERLYINGS[product]["futures_style"],
            )
            frame = target_contracts(
                data["options"][product], product, meta["expiry_months"]
            )
            val_date = valuation_date(frame, product, args.val_date)
            stage(f"{product}: pricing on {val_date:%Y-%m-%d}; hedge {start:%Y-%m-%d} to "
                  f"{end:%Y-%m-%d}")  # fmt: skip
            distributions = data["dividends"].get(product) if kind == "etf" else None
            if kind == "etf" and distributions is None:
                raise FileNotFoundError(f"{where}/dividends/{product}.csv not found")

            # Main pricing: the valuation date only. The hedge below gets the whole frame.
            day = price_day(
                product, val_date, frame[frame["date"] == val_date], data["closes"],
                data["rate"], distributions, p_index * 10_000,
            )  # fmt: skip
            confirmed = (
                (day.quotes["lsm"] - day.quotes["treeAmerican"]).abs()
                <= 2 * day.quotes["lsmSE"] + CONFIRM_TOLERANCE
            ).mean()
            print(f"  {day.val_date:%Y-%m-%d}: {len(day.quotes)} quotes priced, "
                  f"tree confirms LSM on {confirmed:.0%}")  # fmt: skip

            holidays = exchange_holidays(
                UNDERLYINGS[product]["calendar"], start, frame["expiry"].max()
            )
            hedge = backtest(
                # One contract: the ATM put on the nearest expiry, as the report's single option.
                frame[frame["expiry"] == frame["expiry"].min()],
                data["closes"],
                data["rate"],
                kind,
                distributions,
                holidays,
                futures_style,
                legs=("put",),
            )
            hedges[product] = hedge
            for total in hedge.summary[
                hedge.summary["underlyingSecurity"] == "Total"
            ].itertuples():
                print(f"  Short ATM put, hedged with {total.volMode} vol: "
                    f"P&L {total.hedgedPnl:,.0f} vs {total.unhedgedPnl:,.0f} unhedged")  # fmt: skip
            print(f"  Illustrative ATM put on {day.val_date:%Y-%m-%d}")
            run = HistoryRun(
                product=product,
                description=DESCRIPTIONS[product],
                kind=kind,
                model=MODELS["futures-style" if futures_style else kind],
                futures_style=futures_style,
                pulled_utc=pd.Timestamp(meta["pulled_utc"]),
                start=start,
                end=end,
                base_window=BASE_WINDOW,
                window_days=WINDOWS,
                n_strikes=N_STRIKES,
                lsm_paths=LSM_PATHS,
                max_exercise_dates=MAX_EXERCISE_DATES,
                n_steps=MIN_TREE_STEPS,
                confirm_tolerance=CONFIRM_TOLERANCE,
                max_spread=MAX_SPREAD,
                day=day,
                validation=validation_sections(),
                dividend_lattice=dividend_call_lattice(),
                sources=sources,
                hedge=hedge,
                **illustrative_put(day, kind, futures_style),
            )
            out = reports / f"{product}_pricing.xlsx"
            write_report(out, run)
            written.append(out)
            print(f"  Wrote {out}")

        if hedges:
            stage("Delta hedge of the short ATM put, window totals (USD)")
            totals = pd.concat(
                [h.summary.assign(product=p) for p, h in hedges.items()],
                ignore_index=True,
            )
            totals = totals[totals["underlyingSecurity"] == "Total"]
            table = totals.pivot_table(
                index="product", columns="volMode", values="hedgedPnl", sort=False
            ).rename(columns=lambda m: f"hedged ({m})")
            table.insert(
                0,
                "unhedged",
                totals.groupby("product", sort=False)["unhedgedPnl"].first(),
            )
            table.loc["All"] = table.sum()
            print(table.round(0).to_string())

        print("\nDone.")
        for out in written:
            print(f"  {out}")
        print(f"  Log: {log_file}")


if __name__ == "__main__":
    main()
