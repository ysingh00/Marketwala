"""Live equity price (LTP), daily % change, and up/down direction fetcher for NSE and BSE."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from typing import Iterable

import pandas as pd
import requests

from parsing import parse_number

YF_CHART_URL = "https://query1.finance.yahoo.com/v8/finance/chart/{ticker}?range=1d&interval=1d"
BSE_QUOTE_URL = (
    "https://api.bseindia.com/BseIndiaAPI/api/getScripHeaderData/w"
    "?Debtflag=&scripcode={code}&seriesid="
)
BSE_SCRIP_LIST_URL = (
    "https://api.bseindia.com/BseIndiaAPI/api/ListofScripData/w"
    "?Group=&Scripcode=&industry=&segment=Equity&status=Active"
)

_YF_HEADERS = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64)"}
_BSE_HEADERS = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64)",
    "Referer": "https://www.bseindia.com/",
    "Origin": "https://www.bseindia.com",
    "Accept": "application/json, text/plain, */*",
}


def direction_symbol(change: float | None) -> str:
    """Return a pure directional symbol: ▲ (up), ▼ (down), • (flat), or — (unknown)."""
    if change is None or pd.isna(change):
        return "—"
    if change > 0:
        return "▲"
    if change < 0:
        return "▼"
    return "•"


def _fetch_one_yf_quote(symbol: str, timeout: int = 5) -> tuple[str, dict | None]:
    clean = str(symbol or "").strip().upper()
    if not clean:
        return clean, None
    for suffix in (".NS", ".BO"):
        try:
            resp = requests.get(
                YF_CHART_URL.format(ticker=f"{clean}{suffix}"),
                headers=_YF_HEADERS,
                timeout=timeout,
            )
            if resp.status_code != 200:
                continue
            result = (resp.json().get("chart") or {}).get("result") or []
            if not result:
                continue
            meta = result[0].get("meta") or {}
            ltp = meta.get("regularMarketPrice")
            if ltp is None:
                continue
            prev = meta.get("chartPreviousClose") or meta.get("previousClose")
            ltp_val = round(float(ltp), 2)
            change = round(ltp_val - float(prev), 2) if prev else None
            pct_change = round(((ltp_val - float(prev)) / float(prev)) * 100.0, 2) if prev else None
            return clean, {
                "ltp": ltp_val,
                "change": change,
                "pct_change": pct_change,
                "move": direction_symbol(change),
            }
        except (requests.RequestException, ValueError, KeyError, TypeError, ZeroDivisionError):
            continue
    return clean, None


def fetch_nse_quotes(symbols: Iterable[str], max_workers: int = 10) -> dict[str, dict]:
    """Fetch live LTP, daily % change, and ▲/▼ move symbol for NSE ticker symbols."""
    unique_syms = sorted({str(s).strip().upper() for s in symbols if str(s).strip()})
    if not unique_syms:
        return {}
    quotes: dict[str, dict] = {}
    with ThreadPoolExecutor(max_workers=min(max_workers, len(unique_syms))) as pool:
        for sym, info in pool.map(_fetch_one_yf_quote, unique_syms):
            if info is not None:
                quotes[sym] = info
    return quotes


def _fetch_one_bse_quote(scrip_code: str, timeout: int = 5) -> tuple[str, dict | None]:
    code = str(scrip_code or "").strip()
    if not code:
        return code, None
    try:
        resp = requests.get(
            BSE_QUOTE_URL.format(code=code),
            headers=_BSE_HEADERS,
            timeout=timeout,
        )
        if resp.status_code != 200:
            return code, None
        curr = (resp.json() or {}).get("CurrRate") or {}
        raw_ltp = curr.get("LTP")
        if raw_ltp in (None, "", "-", "--"):
            return code, None
        ltp_val = round(parse_number(raw_ltp), 2)
        raw_chg = curr.get("Chg")
        change = round(parse_number(raw_chg), 2) if raw_chg not in (None, "", "--") else None
        raw_pct = curr.get("PcChg")
        if raw_pct not in (None, "", "--"):
            pct_change = round(parse_number(raw_pct), 2)
        elif change is not None and (ltp_val - change) != 0:
            pct_change = round((change / (ltp_val - change)) * 100.0, 2)
        else:
            pct_change = None
        return code, {
            "ltp": ltp_val,
            "change": change,
            "pct_change": pct_change,
            "move": direction_symbol(change),
        }
    except (requests.RequestException, ValueError, KeyError, TypeError, ZeroDivisionError):
        return code, None


def fetch_bse_quotes(scrip_codes: Iterable[str], max_workers: int = 10) -> dict[str, dict]:
    """Fetch live LTP, daily % change, and ▲/▼ move symbol for BSE scrip codes."""
    unique_codes = sorted({str(c).strip() for c in scrip_codes if str(c).strip()})
    if not unique_codes:
        return {}
    quotes: dict[str, dict] = {}
    with ThreadPoolExecutor(max_workers=min(max_workers, len(unique_codes))) as pool:
        for code, info in pool.map(_fetch_one_bse_quote, unique_codes):
            if info is not None:
                quotes[code] = info
    return quotes


def fetch_bse_isin_to_scrip_map(timeout: int = 15) -> dict[str, str]:
    """Fetch active BSE equity list to map ISIN -> BSE scrip code."""
    try:
        resp = requests.get(BSE_SCRIP_LIST_URL, headers=_BSE_HEADERS, timeout=timeout)
        if resp.status_code != 200:
            return {}
        data = resp.json()
        if not isinstance(data, list):
            return {}
        return {
            str(item["ISIN_NUMBER"]).strip().upper(): str(item["SCRIP_CD"]).strip()
            for item in data
            if isinstance(item, dict) and item.get("ISIN_NUMBER") and item.get("SCRIP_CD")
        }
    except (requests.RequestException, ValueError, TypeError):
        return {}


def build_demo_quotes(keys: Iterable[str]) -> dict[str, dict]:
    """Generate deterministic demo LTP, daily % change, and ▲/▼ indicators for offline preview."""
    quotes: dict[str, dict] = {}
    for idx, raw_key in enumerate(sorted({str(k).strip() for k in keys if str(k).strip()})):
        base_price = round(180.0 + (idx * 137.45) % 2400.0, 2)
        chg = round(((idx % 5) - 2) * 14.25, 2)
        prev = base_price - chg
        pct_change = round((chg / prev) * 100.0, 2) if prev else 0.0
        quotes[raw_key] = {
            "ltp": base_price,
            "change": chg,
            "pct_change": pct_change,
            "move": direction_symbol(chg),
        }
    return quotes


def attach_quotes_columns(
    df: pd.DataFrame,
    key_col: str,
    quotes_map: dict[str, dict],
    *,
    key_transform=None,
) -> pd.DataFrame:
    """Return a copy of df with live 'ltp', 'pct_change', and 'move' (▲/▼/•/—) columns."""
    out = df.copy()
    if out.empty:
        out["ltp"] = pd.Series(dtype="float")
        out["pct_change"] = pd.Series(dtype="float")
        out["move"] = pd.Series(dtype="string")
        return out

    def _lookup(val):
        k = str(val or "").strip()
        if key_transform is not None:
            k = key_transform(k)
        return quotes_map.get(k)

    matched = out[key_col].map(_lookup)
    out["ltp"] = matched.map(lambda info: info["ltp"] if isinstance(info, dict) else None)
    out["pct_change"] = matched.map(
        lambda info: info.get("pct_change") if isinstance(info, dict) else None
    )
    out["move"] = matched.map(lambda info: info["move"] if isinstance(info, dict) else "—")
    return out
