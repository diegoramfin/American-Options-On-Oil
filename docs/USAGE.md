# Usage

All commands run from the project root.

## Setup

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## Price and backtest a local data window

No market data or generated workbooks are included. Obtain authorized inputs and place them in
`data/bloomberg/<window>/` before running these commands. The dates below are examples.

```bash
python scripts/price_history.py                          # latest window, all products
python scripts/price_history.py 2026-10-19_2026-10-23    # a specific window
python scripts/price_history.py --only WTI BNO           # some products
python scripts/price_history.py --val-date 2026-10-21    # price another day (default: first)
```

Output: `reports/<window>/<PRODUCT>_pricing.xlsx`, plus a hedge P&L table in the terminal.
Close the workbooks in Excel first, or the write fails.

## Test

```bash
python -m pytest -q                # ~1 min
black src scripts tests            # format before committing
```

## Pull a new window (Bloomberg Terminal machine only)

```bash
pip install --index-url=https://blpapi.bloomberg.com/repository/releases/python/simple/ blpapi

python scripts/bloomberg_pull.py --start 2026-10-19 --end 2026-10-23 \
    --expiry-months 2026-12 2027-01 --dry-run              # show the plan, no connection
python scripts/bloomberg_pull.py --start 2026-10-19 --end 2026-10-23 \
    --expiry-months 2026-12 2027-01                        # pull
python scripts/price_history.py 2026-10-19_2026-10-23      # then price it
```

| Option | Effect |
|---|---|
| `--only WTI USO` | Pull some products only |
| `--contracts-from <window>` | Re-pull exactly the contracts in a saved window, even after they expire |
| `--force` | Replace an existing window folder; the old one is kept until the pull completes |
| `--lookback-days 730` | Days of underlying and rate history before `--start` (default 730) |
| `--futures-months 2` | Futures contracts whose options are listed (CL1..CLn, CO1..COn) |
| `--host`, `--port` | Desktop API address (default `localhost:8194`) |

Run the pull only where your Bloomberg license permits it, with the Terminal running
and logged in. Select expiry months that are still listed when you pull. Keep the input
folder, reports and logs out of commits, issues and pull requests. The workbooks contain
source quotes.

## Files

| Path | Contents |
|---|---|
| `data/bloomberg/<window>/` | Inputs: `options/`, `history/`, `rate.csv`, `dividends/`, `meta.json` |
| `reports/<window>/<PRODUCT>_pricing.xlsx` | `Inputs`, `Quotes` (with Greeks), `Smile`, `Surface`, `Tree`, `Monte Carlo` on one valuation date; `Hedge` over the whole window; `Validation` |
| `reports/<window>/run_<timestamp>.log` | The run's terminal output |
| `docs/REVIEW.md` | Open review items |

## Errors

| Message | Fix |
|---|---|
| `blpapi is not installed` | Pull on a Terminal machine; install blpapi (above) |
| `Could not start a Bloomberg session` | Start and log in to the Terminal |
| `... exists. Pass --force to overwrite it.` | Pick another window, or add `--force` |
| `No history folders in data/bloomberg` | Pull a window first |
| `PermissionError` writing a report | Close the workbook in Excel |
