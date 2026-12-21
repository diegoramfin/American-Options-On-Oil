"""Pull historical option quotes for WTI, Brent, USO and BNO into data/bloomberg/<start>_<end>/.

Run on a Bloomberg Terminal machine (logged in; Desktop API on localhost:8194) with blpapi:
    python -m pip install --index-url=https://blpapi.bloomberg.com/repository/releases/python/simple/ blpapi

Writes one self-contained folder that scripts/price_history.py prices offline
(layout in src/aoo/data.py):
    options/<NAME>.csv     daily PX_BID, PX_ASK, PX_LAST, IVOL_MID, VOLUME, OPEN_INT from
                           --start to --end, with each contract's strike, expiry, type,
                           exercise style, multiplier and underlying
    history/<NAME>.csv     daily closes of each underlying: the ETF, or every futures contract
                           the options deliver into, from --lookback-days before --start
    rate.csv               USGG3M Index, 3-month Treasury yield in percent
    dividends/<NAME>.csv   ETF distributions (DVD_HIST_ALL)
    meta.json              window, tickers, counts, and anything Bloomberg refused

Usage
    python scripts/bloomberg_pull.py --start 2026-10-19 --end 2026-10-23 \\
        --expiry-months 2026-12 2027-01 --dry-run
    python scripts/bloomberg_pull.py --start 2026-10-19 --end 2026-10-23 \\
        --expiry-months 2026-12 2027-01
    python scripts/bloomberg_pull.py ... --contracts-from 2026-10-19_2026-10-23 --force

Contracts: the options in --expiry-months that Bloomberg lists today (OPT_CHAIN, then BDP for
strike, expiry, type, exercise style, multiplier and underlying). Options that expired, or were
delisted, before the pull are missing. --contracts-from FOLDER instead re-pulls exactly the
contracts in a saved folder's options/, so a past window can be re-pulled after expiry.
Bloomberg caps Desktop API data per day and month; option history (contracts x fields x days)
is the expensive part.
"""

import argparse
import json
import shutil
import sys
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from aoo.bbg import (  # noqa: E402
    FUT_HIST_FIELDS,
    HIST_FIELDS,
    OPTION_FIELDS,
    OPTION_HIST_FIELDS,
    RATE_TICKER,
    UNDERLYINGS,
    Bloomberg,
    chain_tickers,
    close_history_rows,
    contracts_in,
    in_expiry_months,
    option_history_rows,
    to_yahoo_chain,
)
from aoo.data import (  # noqa: E402
    DATA_DIR,
    DIVIDENDS,
    HISTORY,
    META_FILE,
    OPTIONS,
    RATE_FILE,
    folder_name,
)

HIST_CHUNK = 50  # option tickers per HistoricalDataRequest


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--start", required=True, help="first valuation date, YYYY-MM-DD")
    p.add_argument("--end", required=True, help="last valuation date, YYYY-MM-DD")
    p.add_argument("--expiry-months", nargs="+", required=True, metavar="YYYY-MM",
                   help="option expiries to pull quotes for")  # fmt: skip
    p.add_argument("--only", nargs="+", choices=list(UNDERLYINGS), default=list(UNDERLYINGS))
    p.add_argument("--futures-months", type=int, default=2,
                   help="option chains on the first N futures contracts (CL1..CLN, CO1..CON)")  # fmt: skip
    p.add_argument("--contracts-from", metavar="FOLDER",
                   help="re-pull the contracts in data/bloomberg/FOLDER/options/ instead of "
                        "today's OPT_CHAIN")  # fmt: skip
    p.add_argument("--lookback-days", type=int, default=730,
                   help="calendar days of underlying and rate history before --start")  # fmt: skip
    p.add_argument("--force", action="store_true", help="overwrite an existing output folder")
    p.add_argument("--host", default="localhost")
    p.add_argument("--port", type=int, default=8194)
    p.add_argument("--dry-run", action="store_true", help="print the plan and exit")
    args = p.parse_args()
    args.start, args.end = pd.Timestamp(args.start), pd.Timestamp(args.end)
    if args.end < args.start:
        p.error("--end is before --start")
    args.history_start = args.start - pd.Timedelta(days=args.lookback_days)
    return args


def plan(args, out: Path) -> None:
    print(f"Output: {out}" + ("  (exists; --force to overwrite)" if out.exists() else ""))
    print(f"Option quotes {args.start:%Y-%m-%d} to {args.end:%Y-%m-%d}, expiries in "
          f"{', '.join(args.expiry_months)}; fields {', '.join(OPTION_HIST_FIELDS)}")  # fmt: skip
    if args.contracts_from:
        print(f"Contracts: those in {DATA_DIR / args.contracts_from / OPTIONS}")
    else:
        print(f"Contracts: OPT_CHAIN today, then BDP {', '.join(OPTION_FIELDS)}")
    for name in args.only:
        u = UNDERLYINGS[name]
        if u["kind"] == "future":
            root = u["ticker"].split("1 ")[0]
            generics = ", ".join(f"{root}{i} Comdty" for i in range(1, args.futures_months + 1))
            print(f"  {name:<6} options on the contracts behind {generics}; closes of each")
        else:
            print(f"  {name:<6} options on {u['ticker']}; its closes and DVD_HIST_ALL")
    print(f"Underlying closes and {RATE_TICKER} from {args.history_start:%Y-%m-%d}")


def futures_contracts(bbg: Bloomberg, generic: str, months: int) -> list[str]:
    """CL1 Comdty → ['CLF7 Comdty', 'CLG7 Comdty', ...] (the contracts generics point to now)."""
    root = generic.split("1 ")[0]
    generics = [f"{root}{i} Comdty" for i in range(1, months + 1)]
    resolved = bbg.bdp(generics, ["FUT_CUR_GEN_TICKER"])["FUT_CUR_GEN_TICKER"].dropna()
    return [f"{t} Comdty" for t in resolved]


def pull_chain(bbg: Bloomberg, name: str, months: int, spot: float | None) -> pd.DataFrame:
    """Today's option chain, in the Yahoo chain columns plus Bloomberg extras."""
    u = UNDERLYINGS[name]
    roots = futures_contracts(bbg, u["ticker"], months) if u["kind"] == "future" else [u["ticker"]]
    tickers = []
    for root in roots:
        found = chain_tickers(bbg.bds(root, "OPT_CHAIN"))
        print(f"  {name}: {len(found)} options on {root}")
        tickers += found
    if not tickers:
        return pd.DataFrame()
    return to_yahoo_chain(bbg.bdp(tickers, OPTION_FIELDS), spot if u["kind"] == "etf" else None)


def underlying_securities(name: str, contracts: pd.DataFrame) -> list[str]:
    """The ETF ticker, or each futures contract the options deliver into ('CLF7 Comdty')."""
    if UNDERLYINGS[name]["kind"] == "etf":
        return [UNDERLYINGS[name]["ticker"]]
    return sorted(f"{t.strip()} Comdty" for t in contracts["underlyingTicker"].dropna().unique())


def pull_option_quotes(bbg: Bloomberg, contracts: pd.DataFrame, start, end) -> pd.DataFrame:
    tickers = contracts["contractSymbol"].tolist()
    histories = {}
    for i in range(0, len(tickers), HIST_CHUNK):
        histories |= bbg.bdh(tickers[i : i + HIST_CHUNK], OPTION_HIST_FIELDS, start, end)
    return option_history_rows(contracts, histories, start, end)


def main() -> None:
    args = parse_args()
    out = DATA_DIR / folder_name(args.start, args.end)
    if args.dry_run:
        plan(args, out)
        return
    if out.exists() and not args.force:
        sys.exit(f"{out} exists. Pass --force to overwrite it.")
    # Write to a scratch folder and swap it in at the end, so a failed pull never destroys an
    # existing folder (which may also be the --contracts-from source).
    final, out = out, out.with_name(out.name + ".partial")
    if out.exists():
        shutil.rmtree(out)
    for sub in (OPTIONS, HISTORY, DIVIDENDS):
        (out / sub).mkdir(parents=True)

    pulled = datetime.now(timezone.utc).isoformat()
    meta = {
        "start": f"{args.start:%Y-%m-%d}",
        "end": f"{args.end:%Y-%m-%d}",
        "expiry_months": args.expiry_months,
        "option_fields": OPTION_HIST_FIELDS,
        "rate_ticker": RATE_TICKER,
        "contracts_listed_utc": None if args.contracts_from else pulled,
        "contracts_from": args.contracts_from,
        "options_pulled_utc": pulled,
        "pulled_utc": pulled,
        "note": "Contracts are the options Bloomberg listed when the contracts were chosen; "
        "contracts listed during the window but delisted before then are not included.",
        "tickers": {},
    }

    with Bloomberg(args.host, args.port) as bbg:
        for name in args.only:
            u = UNDERLYINGS[name]
            print(name)
            if args.contracts_from:
                src = DATA_DIR / args.contracts_from / OPTIONS / f"{name}.csv"
                chain = contracts_in(pd.read_csv(src))
                print(f"  {len(chain)} contracts from {src}")
            else:
                spot = None
                if u["kind"] == "etf":
                    last = bbg.bdp([u["ticker"]], ["PX_LAST"])["PX_LAST"]
                    spot = float(last.iloc[0]) if len(last) and pd.notna(last.iloc[0]) else None
                chain = pull_chain(bbg, name, args.futures_months, spot)

            contracts = in_expiry_months(chain, args.expiry_months) if len(chain) else chain
            if contracts.empty:
                print(f"  no contracts expiring in {', '.join(args.expiry_months)}")
                continue
            quotes = pull_option_quotes(bbg, contracts, args.start, args.end)
            quotes.to_csv(out / OPTIONS / f"{name}.csv", index=False, date_format="%Y-%m-%d")
            has_quote = quotes[OPTION_HIST_FIELDS].notna().any(axis=1)
            print(f"  {len(contracts)} contracts, {int(has_quote.sum())} of {len(quotes)} "
                  "contract-days quoted")  # fmt: skip

            securities = underlying_securities(name, contracts)
            fields = FUT_HIST_FIELDS if u["kind"] == "future" else HIST_FIELDS
            closes = close_history_rows(bbg.bdh(securities, fields, args.history_start, args.end))
            closes.to_csv(out / HISTORY / f"{name}.csv", index=False, date_format="%Y-%m-%d")
            print(f"  closes: {', '.join(securities)} ({len(closes)} rows)")

            if u["kind"] == "etf":
                div = bbg.bds(u["ticker"], "DVD_HIST_ALL")
                div.to_csv(out / DIVIDENDS / f"{name}.csv", index=False)
                print(f"  {len(div)} distributions on record")

            meta["tickers"][name] = {
                **u,
                "history_start": f"{args.history_start:%Y-%m-%d}",
                "chain_rows": None if args.contracts_from else len(chain),
                "contracts_requested": len(contracts),
                "contracts_with_non_null_quotes": int(
                    quotes.loc[has_quote, "contractSymbol"].nunique()
                ),
                "output_rows": len(quotes),
                "rows_with_any_quote": int(has_quote.sum()),
                "underlyings": securities,
            }

        rate = bbg.bdh([RATE_TICKER], ["PX_LAST"], args.history_start, args.end).get(RATE_TICKER)
        rate = rate["PX_LAST"].dropna() if rate is not None else pd.Series(dtype=float)
        rate.rename("Close").rename_axis("Date").to_csv(out / RATE_FILE, date_format="%Y-%m-%d")
        print(f"Rate: {RATE_TICKER} " + (f"{rate.iloc[-1]:.3f}%" if len(rate) else "no data"))
        meta["bloomberg_errors"] = bbg.errors.as_dict()

    (out / META_FILE).write_text(json.dumps(meta, indent=2, default=str))
    if final.exists():  # only reached with --force
        old = final.with_name(final.name + ".old")
        final.rename(old)
        out.rename(final)
        shutil.rmtree(old)
    else:
        out.rename(final)
    n_err = len(meta["bloomberg_errors"]["securities"]) + len(meta["bloomberg_errors"]["fields"])
    print(f"\nSaved {final}" + (f"  ({n_err} Bloomberg errors in meta.json)" if n_err else ""))


if __name__ == "__main__":
    main()
