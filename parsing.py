"""Shared date, number, deal-side, and CSV parsing helpers for NSE and BSE."""

from __future__ import annotations

import io
from datetime import date, datetime, timedelta, timezone
from typing import Any

import pandas as pd

DEFAULT_LOOKBACK_DAYS = 7


def filter_recent_rows(
    rows: list[dict[str, Any]],
    *,
    date_key: str = "trade_date",
    lookback_days: int = DEFAULT_LOOKBACK_DAYS,
    reference_date: date | None = None,
) -> list[dict[str, Any]]:
    """Keep only rows whose date string falls within the last lookback_days days."""
    if lookback_days < 0:
        return list(rows)
    cutoff_iso = ((reference_date or date.today()) - timedelta(days=lookback_days)).isoformat()
    kept: list[dict[str, Any]] = []
    for row in rows:
        raw_val = row.get(date_key)
        val_iso = raw_val.isoformat() if isinstance(raw_val, date) else str(raw_val or "")[:10]
        if val_iso and val_iso >= cutoff_iso:
            kept.append(row)
    return kept


def utc_now_iso() -> str:
    """Return current UTC timestamp in ISO-8601 format."""
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def parse_number(value: Any) -> float:
    """Parse comma-formatted numbers safely, returning 0.0 for blank/NA markers."""
    if value is None or value == "":
        return 0.0
    if isinstance(value, (int, float)):
        if pd.isna(value):
            return 0.0
        return float(value)
    cleaned = str(value).replace(",", "").strip()
    if cleaned in {"-", "--", "NA", "N/A", ""}:
        return 0.0
    return float(cleaned)


def parse_indian_date(raw_date: Any, fallback: date | None = None) -> str:
    """Parse common NSE/BSE date strings into ISO YYYY-MM-DD."""
    if raw_date is None or str(raw_date).strip() == "":
        return (fallback or date.today()).isoformat()
    text = str(raw_date).strip()
    for fmt in (
        "%d-%b-%Y",
        "%d-%B-%Y",
        "%Y-%m-%d",
        "%d-%m-%Y",
        "%d/%m/%Y",
        "%d-%b-%y",
        "%d %b %Y",
    ):
        try:
            return datetime.strptime(text, fmt).date().isoformat()
        except ValueError:
            continue
    parsed = pd.to_datetime(text, dayfirst=True, errors="coerce")
    if pd.notna(parsed):
        return parsed.date().isoformat()
    return (fallback or date.today()).isoformat()


def normalize_buy_sell(raw_side: Any) -> str:
    """Normalize BUY/SELL/B/S indicators into BUY, SELL, or UNKNOWN."""
    text = str(raw_side or "").strip().upper()
    if text.startswith("B"):
        return "BUY"
    if text.startswith("S"):
        return "SELL"
    return text or "UNKNOWN"


def parse_deals_csv(
    raw_bytes: bytes, deal_type: str = "BULK", exchange: str = "NSE"
) -> list[dict]:
    """Parse an NSE or BSE bulk/block deals CSV file into normalized deal records."""
    df = pd.read_csv(io.BytesIO(raw_bytes))
    df.columns = [str(col).strip().upper() for col in df.columns]

    def _pick(row: pd.Series, *candidates: str, default: Any = "") -> Any:
        for col in candidates:
            if col in row.index and pd.notna(row[col]):
                return row[col]
        return default

    fetched_at = utc_now_iso()
    rows: list[dict] = []
    for _, row in df.iterrows():
        security_code = str(
            _pick(row, "SECURITY CODE", "SCRIP CODE", "CODE", default="")
        ).strip()
        security_name = str(
            _pick(row, "SECURITY NAME", "SCRIP NAME", "COMPANY", "NAME", default="")
        ).strip()
        symbol = str(_pick(row, "SYMBOL", default="")).strip().upper()
        if not symbol:
            symbol = (security_name or security_code).upper()
        if not symbol:
            continue

        qty = int(
            round(
                parse_number(
                    _pick(row, "QUANTITY TRADED", "QTY", "QUANTITY", default=0)
                )
            )
        )
        price = round(
            parse_number(
                _pick(
                    row,
                    "TRADE PRICE / WGHT. AVG. PRICE",
                    "TRADE PRICE",
                    "WATP",
                    "PRICE",
                    default=0,
                )
            ),
            2,
        )
        rows.append(
            {
                "trade_date": parse_indian_date(
                    _pick(row, "DATE", "TRADE DATE", "DEAL DATE", default="")
                ),
                "deal_type": deal_type.upper(),
                "symbol": symbol,
                "security_code": security_code,
                "security_name": security_name or symbol,
                "client_name": str(
                    _pick(row, "CLIENT NAME", "CLIENT", default="UNKNOWN")
                ).strip(),
                "buy_sell": normalize_buy_sell(
                    _pick(row, "BUY / SELL", "BUY/SELL", "BUYSELL", "DEAL TYPE", "B/S")
                ),
                "quantity": qty,
                "price": price,
                "value_cr": round((qty * price) / 1e7, 2),
                "remarks": str(_pick(row, "REMARKS", default="")).strip(),
                "fetched_at": fetched_at,
                "exchange": exchange.upper(),
            }
        )
    return rows
