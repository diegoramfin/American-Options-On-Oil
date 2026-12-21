# American Options on Crude Oil (FE 620)

Prices American options on WTI and Brent crude over a window of historical trading days, from
Bloomberg data. Four products:

| Product | Options on | Exercise |
|---|---|---|
| WTI | NYMEX WTI futures (CL), each option against the contract it delivers into | American |
| BRENT | ICE Brent futures (CO), likewise; futures-style margined (no premium paid, marked to market daily) | American |
| USO | United States Oil Fund ETF | American |
| BNO | United States Brent Oil Fund ETF | American |

Longstaff-Schwartz Monte Carlo (LSM) is the main pricer; a binomial tree confirms it and gives
the Greeks. A backtest delta-hedges the short at-the-money put on the nearest expiry over the same days.

## Quick start

Every command and option: [docs/USAGE.md](docs/USAGE.md). Run from the project root.

    python3 -m venv .venv && source .venv/bin/activate
    pip install -r requirements.txt

    python -m pytest -q                # validation tests (~1 min)
    black src scripts tests            # format before committing

## Data access

The tests run offline with synthetic inputs and textbook examples. This repository contains
no market data. For historical pricing and hedging, run the pull script with your own
authorized Bloomberg access in an environment permitted by your license.
See [the input layout and examples](docs/USAGE.md).

Keep downloaded quotes, metadata, logs and generated reports out of Git. The pricing
workbooks include market quotes as well as model results. Check your data agreement
before sharing any output or moving it to another machine.

## Pipeline

    Bloomberg ─► scripts/bloomberg_pull.py ─► data/bloomberg/<start>_<end>/ ─► scripts/price_history.py ─► reports/<start>_<end>/<PRODUCT>_pricing.xlsx
                  (Terminal machine)            (frozen inputs)                  (offline)

### 1. Pull (Bloomberg Terminal machine only)

Choose dates and expiry months that are available to you. The dates below illustrate the
command syntax. Use `--dry-run` first to check the request without connecting to Bloomberg.

    pip install --index-url=https://blpapi.bloomberg.com/repository/releases/python/simple/ blpapi

    python scripts/bloomberg_pull.py --start 2026-10-19 --end 2026-10-23 --expiry-months 2026-12 2027-01 --dry-run
    python scripts/bloomberg_pull.py --start 2026-10-19 --end 2026-10-23 --expiry-months 2026-12 2027-01

- The contracts are the options Bloomberg lists **on the day of the pull** (`OPT_CHAIN`) in
  the expiry months given. Daily quotes are then pulled for them over the window. Options that
  expired or were delisted before the pull are missing.
- To re-pull exactly the contracts of a saved folder, for example after its options have
  expired, pass `--contracts-from 2026-10-19_2026-10-23`.
- An existing folder is kept unless you pass `--force`. Even with `--force`, the new pull
  replaces it only after it completes.
- Option history is the expensive part of Bloomberg's Desktop API data limits.

### 2. Data folder

Every input the pricing uses is in one folder (layout defined in `src/aoo/data.py`):

| Path | Contents |
|---|---|
| `meta.json` | Window, expiry months, tickers, row counts, pull times, Bloomberg errors |
| `options/<NAME>.csv` | One row per contract and day: strike, expiry, type, exercise style, multiplier, underlying, then `PX_BID`, `PX_ASK`, `PX_LAST`, `IVOL_MID`, `VOLUME`, `OPEN_INT` |
| `history/<NAME>.csv` | `Date, security, PX_LAST, ...`: the ETF, or each futures contract the options deliver into |
| `rate.csv` | `USGG3M Index` (3-month Treasury yield, percent) |
| `dividends/<NAME>.csv` | ETF distributions (`DVD_HIST_ALL`) |

### 3. Price

    python scripts/price_history.py                          # latest window, all four products
    python scripts/price_history.py 2026-10-19_2026-10-23 --only WTI BNO
    python scripts/price_history.py --val-date 2026-10-21              # price another day of the window

The output is one workbook per product, `reports/<start>_<end>/<PRODUCT>_pricing.xlsx`, and a
table of the hedge backtest's window totals printed at the end. The terminal output is also
saved to `reports/<start>_<end>/run_<timestamp>.log`.

## Pricing conventions

For each day, underlying and expiry, the pipeline keeps the **four listed strikes on either side
of ATM**, calls and puts. ATM is the listed strike nearest the underlying close.

| Input | Source |
|---|---|
| Market price | ETF options: bid/ask mid, two-sided, spread ≤ 50% of mid. Futures options: daily `PX_LAST` settlement; Bloomberg history has no bid/ask for them |
| S | Close of the option's own underlying on the valuation date |
| r | `USGG3M Index` on or before the valuation date. Brent: 0 in the models, since futures-style options are not discounted; the hedge's cash still earns r |
| σ | 63-trading-day (3m) historical volatility of the underlying; 6m and 1m are also shown |
| q, WTI and Brent | q = r: the futures price has zero risk-neutral drift, so the European control is Black-76 (Brent: r = q = 0, Black-76 without discounting, and early exercise is worth nothing) |
| q, USO and BNO | Trailing 12-month cash distributions / spot, splits excluded |
| T | Trading days to expiry / 252: weekdays less exchange holidays (US exchanges for WTI, USO, BNO; ICE Futures Europe for Brent; `src/aoo/dates.py`) |

One model (GBM with constant r, q and σ), solved three ways:

| Role | Method |
|---|---|
| Main price | LSM: 100,000 priced paths per expiry shared by its strikes, daily exercise up to 50 dates. The exercise rule is fitted on another 100,000 paths (out of sample, so the price is not biased up), with continuation floored at the European value |
| Confirmation | Binomial tree, one step per trading day (at least 100), with Hull's control variate: American tree + (Black-Scholes − European tree). Confirmed when \|LSM − tree\| ≤ 2 s.e. + $0.01 |
| Implied vol | Solved on the tree (root-finding needs a smooth price; LSM is noisy) |
| European benchmark | Black-Scholes, which is Black-76 for futures (q = r); American − European = early-exercise premium |
| Greeks | From the same American tree: delta, gamma and theta from its first nodes; vega and rho by repricing with σ ± 1 point and r ± 10 bp (for futures, q moves with r) |

Greeks are shown per unit of the underlying: vega per vol point, theta per trading day, rho per
1% of rate (zero for Brent).

## Delta-hedge backtest

`src/aoo/hedge.py`, run by `price_history.py` for each product:

- **Position:** on the first day, sell the at-the-money put on the nearest expiry — the listed
  strike nearest the underlying with a valid price every day. Hold it to the last day, marked
  at market prices.
- **Hedge:** each close, hold h = m × put delta units of the option's own
  underlying: the ETF, or the futures contract the option delivers into. Trades are at the
  close with no costs.
- **Cash:** the premium earns the USGG3M rate. ETF shares are paid from cash; futures need no
  cash, and their daily gain or loss settles into it. Brent options are futures-style
  margined: no premium is received, and their daily change in value settles into cash too.
- **Two hedge ratios:** Greeks at each option's implied vol, and at the 3m historical σ.
- **Attribution per day:** option delta, hedge, gamma (−½ m Γ dS²), theta, vega (vega ×
  change in implied vol) and interest. The residual is what they leave unexplained.

## Workbook

Each workbook has eight sheets. `Inputs`, `Quotes` (with Greeks), `Smile` and `Surface` price
one valuation date: `--val-date`, by default the first trading date of the window (the hedge's
entry date). The rest:

- `Hedge`: the puts held, window P&L and attribution for each hedge vol, a chart of
  cumulative P&L, and the daily detail. Its P&L columns are formulas on the marks and the
  hedge.
- `Tree` and `Monte Carlo` show the ATM put nearest one month on the same valuation date
  as `Quotes`.
- `Validation` counts LSM confirmed by the tree, and the put-call bounds, by expiry on the
  valuation date.

Blue = input, black = formula, green = link to another sheet.

- K / S always uses the row's own underlying.
- The workbook shows "n/a" when a volatility lookback has too few observations.
- The fitted surface covers only the K / S range that every expiry spans.

## Code

| Module | Role |
|---|---|
| `src/aoo/bbg.py` | Bloomberg Desktop API client and the pull's pure table transforms |
| `src/aoo/data.py` | Data folder layout and offline loader |
| `src/aoo/pricing.py` | Settings, quote filter, per-expiry pricing engine, parity bounds, ATM put study |
| `src/aoo/greeks.py` | Greeks from the tree (American) and in closed form (Black-Scholes / Black-76) |
| `src/aoo/hedge.py` | Delta-hedge backtest of the short ATM put, with P&L attribution |
| `src/aoo/vol.py` | Historical volatility (6m / 3m / 1m lookbacks) |
| `src/aoo/dates.py` | Exchange holiday calendars; time to expiry in trading years |
| `src/aoo/bs.py` | Black-Scholes European price |
| `src/aoo/tree.py` | Binomial tree: confirmation pricer, lattice, implied vol |
| `src/aoo/lsm.py` | Main pricer: LSM with a Black-Scholes control variate |
| `src/aoo/validation.py` | Dummy-data and textbook (Hull) validation cases |
| `src/aoo/report.py` | Excel layout only |
| `scripts/bloomberg_pull.py` | Bloomberg → data folder |
| `scripts/price_history.py` | Data folder → priced, hedged workbooks |

Each model module's docstring states its assumptions and formulas.

## Validation

- `tests/test_pricers.py`: dummy data (S = K = 100, T = 1, r = 5%, σ = 20%) and Hull textbook
  values for the tree, Black-Scholes and LSM.
- `tests/test_history.py`: quote selection and filters, q conventions, put-call bounds, the
  surface fit, the pull's table transforms, the folder loader and the workbook layout.
- `tests/test_greeks_hedge.py`: tree Greeks against the closed form, closed-form Greeks against
  Hull's printed values, and the backtest on synthetic markets. Those tests check the sign of
  the hedged P&L when moves are below or above implied, that the portfolio is self-financing,
  and that gamma and theta explain the P&L.
- Each workbook's `Validation` sheet: the same reference cases (Greeks included), LSM
  confirmed by the tree per quote, and put-call bounds on market prices.

Open review items: [docs/REVIEW.md](docs/REVIEW.md).
