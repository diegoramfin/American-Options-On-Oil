"""Layout of a Bloomberg history folder and its offline loader.

scripts/bloomberg_pull.py writes a folder; scripts/price_history.py reads it with load_history.
Nothing here touches the network.

    data/bloomberg/<start>_<end>/
        meta.json             window, expiry months, tickers, counts, Bloomberg errors
        options/<NAME>.csv    daily option quotes, one row per contract and date, with the
                              contract's strike, expiry, type, exercise style, multiplier
                              and underlying
        history/<NAME>.csv    Date, security, PX_LAST (+ any other pulled fields); ETFs have one
                              security, futures one per contract the options deliver into
        rate.csv              Date, Close: USGG3M Index, percent
        dividends/<NAME>.csv  ETF distributions (DVD_HIST_ALL)
"""

import json
import re
from pathlib import Path

import pandas as pd

DATA_DIR = Path(__file__).resolve().parents[2] / "data" / "bloomberg"
OPTIONS, HISTORY, DIVIDENDS = "options", "history", "dividends"
RATE_FILE, META_FILE = "rate.csv", "meta.json"
FOLDER_PATTERN = re.compile(r"^\d{4}-\d{2}-\d{2}_\d{4}-\d{2}-\d{2}$")


def folder_name(start, end) -> str:
    """'2026-10-19_2026-10-23' for a pull from 2026-10-19 to 2026-10-23."""
    return f"{pd.Timestamp(start):%Y-%m-%d}_{pd.Timestamp(end):%Y-%m-%d}"


def history_folders(root: Path = DATA_DIR) -> list[str]:
    """Names of the history folders under root, oldest window first."""
    return sorted(p.name for p in root.glob("*") if p.is_dir() and FOLDER_PATTERN.match(p.name))


def resolve(name: str | None = None, root: Path = DATA_DIR) -> Path:
    """data/bloomberg/<name>; the latest window when name is None."""
    if name is None:
        names = history_folders(root)
        if not names:
            raise FileNotFoundError(f"No history folders in {root}; run scripts/bloomberg_pull.py")
        name = names[-1]
    folder = root / name
    if not (folder / META_FILE).exists():
        raise FileNotFoundError(f"{folder / META_FILE} not found")
    return folder


def _read_csv(path: Path, **read_kw) -> pd.DataFrame:
    """read_csv, but an empty file (e.g. an ETF with no DVD_HIST_ALL rows) is an empty frame."""
    try:
        return pd.read_csv(path, **read_kw)
    except pd.errors.EmptyDataError:
        return pd.DataFrame()


def _per_product(folder: Path, sub: str, **read_kw) -> dict[str, pd.DataFrame]:
    return {p.stem: _read_csv(p, **read_kw) for p in sorted((folder / sub).glob("*.csv"))}


def load_history(name: str | None = None, root: Path = DATA_DIR) -> dict:
    """Everything pricing needs from one folder.

    Returns meta, folder, options[product] (date and expiry parsed), closes[security] (PX_LAST
    series by date), rate (percent series by date) and dividends[product].
    """
    folder = resolve(name, root)
    closes = {}
    for frame in _per_product(folder, HISTORY, parse_dates=["Date"]).values():
        for security, group in frame.groupby("security"):
            closes[security] = (
                group.set_index("Date")["PX_LAST"].astype(float).dropna().sort_index()
            )
    rate = pd.read_csv(folder / RATE_FILE, parse_dates=["Date"]).set_index("Date")["Close"]
    return {
        "folder": folder,
        "meta": json.loads((folder / META_FILE).read_text()),
        "options": _per_product(folder, OPTIONS, parse_dates=["date", "expiry"]),
        "closes": closes,
        "rate": rate.astype(float).dropna().sort_index(),
        "dividends": _per_product(folder, DIVIDENDS),
    }
