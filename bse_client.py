"""BSE India bulk/block deals and promoter pledge/unpledge JSON API client."""

from __future__ import annotations

from datetime import date, timedelta
from html.parser import HTMLParser
from typing import Any

import pandas as pd
import requests

from parsing import (
    DEFAULT_LOOKBACK_DAYS,
    filter_recent_rows,
    normalize_buy_sell,
    parse_deals_csv,
    parse_indian_date,
    parse_number,
    utc_now_iso,
)

BSE_HOME_URL = "https://www.bseindia.com"
BSE_BULK_API_URL = "https://api.bseindia.com/BseIndiaAPI/api/BulkDeal_Beta/w"
BSE_BLOCK_API_URL = "https://api.bseindia.com/BseIndiaAPI/api/BlockDeal_Beta/w"
BSE_SDD_PLEDGE_API_URL = "https://api.bseindia.com/BseIndiaAPI/api/sddpledge/w"

BSE_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/131.0.0.0 Safari/537.36"
    ),
    "Accept": "application/json, text/plain, */*",
    "Accept-Language": "en-US,en;q=0.9",
    "Accept-Encoding": "gzip, deflate",
    "Referer": BSE_HOME_URL + "/",
    "Origin": BSE_HOME_URL,
}


class BseFetchError(RuntimeError):
    """Raised when BSE deal endpoints fail or reject automated requests."""


class _HtmlTableParser(HTMLParser):
    """Lightweight HTML table extractor using Python's built-in HTMLParser."""

    def __init__(self) -> None:
        super().__init__()
        self.tables: list[list[list[str]]] = []
        self._in_table = False
        self._in_row = False
        self._in_cell = False
        self._current_table: list[list[str]] = []
        self._current_row: list[str] = []
        self._current_cell: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        tag_l = tag.lower()
        if tag_l == "table":
            self._in_table = True
            self._current_table = []
        elif tag_l == "tr" and self._in_table:
            self._in_row = True
            self._current_row = []
        elif tag_l in ("td", "th") and self._in_row:
            self._in_cell = True
            self._current_cell = []

    def handle_endtag(self, tag: str) -> None:
        tag_l = tag.lower()
        if tag_l in ("td", "th") and self._in_cell:
            self._in_cell = False
            self._current_row.append("".join(self._current_cell).strip())
        elif tag_l == "tr" and self._in_row:
            self._in_row = False
            if any(cell for cell in self._current_row):
                self._current_table.append(self._current_row)
        elif tag_l == "table" and self._in_table:
            self._in_table = False
            if self._current_table:
                self.tables.append(self._current_table)

    def handle_data(self, data: str) -> None:
        if self._in_cell:
            self._current_cell.append(data)


def _extract_bse_deal_rows(html_text: str, deal_type: str) -> list[dict]:
    """Parse BSE bulk/block deal HTML tables into normalized deal records."""
    parser = _HtmlTableParser()
    parser.feed(html_text)
    fetched_at = utc_now_iso()
    rows: list[dict] = []

    for table in parser.tables:
        if len(table) < 2:
            continue
        headers = [h.strip().upper() for h in table[0]]
        if not any("CLIENT" in h for h in headers) or not any("DEAL" in h or "DATE" in h for h in headers):
            continue

        col_idx = {name: idx for idx, name in enumerate(headers)}

        def _cell(raw_row: list[str], *candidates: str, default: str = "") -> str:
            for cand in candidates:
                for hdr, idx in col_idx.items():
                    if cand in hdr and idx < len(raw_row):
                        return raw_row[idx].strip()
            return default

        for raw_row in table[1:]:
            sec_code = _cell(raw_row, "SECURITY CODE", "SCRIP CODE")
            sec_name = _cell(raw_row, "SECURITY NAME", "SCRIP NAME", "COMPANY")
            symbol = (sec_name or sec_code).upper()
            if not symbol:
                continue
            qty = int(round(parse_number(_cell(raw_row, "QUANTITY", "QTY", default="0"))))
            price = round(parse_number(_cell(raw_row, "PRICE", default="0")), 2)
            if qty <= 0:
                continue
            rows.append(
                {
                    "trade_date": parse_indian_date(_cell(raw_row, "DEAL DATE", "DATE")),
                    "deal_type": deal_type.upper(),
                    "symbol": symbol,
                    "security_code": sec_code,
                    "security_name": sec_name or symbol,
                    "client_name": _cell(raw_row, "CLIENT", default="UNKNOWN") or "UNKNOWN",
                    "buy_sell": normalize_buy_sell(_cell(raw_row, "DEAL TYPE", "BUY", "B/S")),
                    "quantity": qty,
                    "price": price,
                    "value_cr": round((qty * price) / 1e7, 2),
                    "remarks": "",
                    "fetched_at": fetched_at,
                }
            )
    return rows


def _extract_bse_json_rows(payload: Any, deal_type: str) -> list[dict]:
    """Normalize JSON records from BSE BulkDeal_Beta/w or BlockDeal_Beta/w."""
    if not isinstance(payload, dict):
        raise BseFetchError(f"Unexpected JSON payload from BSE {deal_type.lower()} endpoint.")

    records = payload.get("Table")
    if records is None:
        return []
    if not isinstance(records, list):
        raise BseFetchError(f"Unexpected Table format from BSE {deal_type.lower()} endpoint.")

    fetched_at = utc_now_iso()
    rows: list[dict] = []
    for item in records:
        if not isinstance(item, dict):
            continue
        sec_code = str(item.get("SCRIP_CODE") or "").strip()
        sec_name = str(item.get("ScripName") or item.get("SCRIP_NAME") or "").strip()
        symbol = (sec_name or sec_code).upper()
        if not symbol:
            continue
        qty = int(round(parse_number(item.get("QUANTITY"))))
        price = round(parse_number(item.get("PRICE")), 2)
        if qty <= 0:
            continue
        rows.append(
            {
                "trade_date": parse_indian_date(item.get("DEAL_DATE") or item.get("SENDTOWEBSITE")),
                "deal_type": deal_type.upper(),
                "symbol": symbol,
                "security_code": sec_code,
                "security_name": sec_name or symbol,
                "client_name": str(item.get("CLIENT_NAME") or "UNKNOWN").strip(),
                "buy_sell": normalize_buy_sell(item.get("TRANSACTION_TYPE")),
                "quantity": qty,
                "price": price,
                "value_cr": round((qty * price) / 1e7, 2),
                "remarks": "",
                "fetched_at": fetched_at,
            }
        )
    return rows


def normalize_pledge_action(raw_trans_type: Any) -> str:
    """Classify BSE SDD pledge transaction type into Pledge, Unpledge, Invocation, or Other."""
    lower = str(raw_trans_type or "").strip().lower()
    if "invok" in lower or "invoc" in lower:
        return "Invocation"
    if "release" in lower or "revok" in lower or "unpledge" in lower:
        return "Unpledge"
    if "creation" in lower or "pledge" in lower or "encumb" in lower:
        return "Pledge"
    return "Other"


def _extract_bse_pledge_rows(
    payload: Any,
    *,
    lookback_days: int = DEFAULT_LOOKBACK_DAYS,
    reference_date: date | None = None,
) -> list[dict]:
    """Normalize promoter pledge & unpledge records from BSE sddpledge/w."""
    if not isinstance(payload, dict):
        raise BseFetchError("Unexpected JSON payload from BSE sddpledge endpoint.")

    records = payload.get("Table")
    if records is None:
        return []
    if not isinstance(records, list):
        raise BseFetchError("Unexpected Table format from BSE sddpledge endpoint.")

    cutoff_iso = ((reference_date or date.today()) - timedelta(days=lookback_days)).isoformat()
    fetched_at = utc_now_iso()
    rows: list[dict] = []

    for item in records:
        if not isinstance(item, dict):
            continue
        raw_trans_date = str(item.get("DATE_Trans") or "")[:10]
        trans_date = parse_indian_date(raw_trans_date) if raw_trans_date else ""
        if not trans_date or trans_date < cutoff_iso:
            continue

        raw_disclosed = str(item.get("created_date") or "")[:10]
        disclosed_date = parse_indian_date(raw_disclosed) if raw_disclosed else trans_date

        lender = str(
            item.get("name_entity_favor_shares_encumbered")
            or item.get("name_of_ultimate_lender")
            or ""
        ).strip()
        raw_type = str(item.get("Trans_Type") or "").strip()
        rec_id = item.get("RTAReg31_Id")
        record_id = str(rec_id) if rec_id is not None else (
            f"{trans_date}:{item.get('Pro_ISIN')}:{item.get('Prom_Name')}:{raw_type}:{item.get('QTY_Trans')}"
        )

        rows.append(
            {
                "record_id": record_id,
                "trans_date": trans_date,
                "disclosed_date": disclosed_date,
                "company_name": str(item.get("Com_Name") or "").strip(),
                "isin": str(item.get("Pro_ISIN") or "").strip(),
                "promoter_name": str(item.get("Prom_Name") or "UNKNOWN").strip(),
                "action_type": normalize_pledge_action(raw_type),
                "raw_trans_type": raw_type,
                "quantity": int(round(parse_number(item.get("QTY_Trans")))),
                "pct_equity": round(parse_number(item.get("Per_EncShare")), 2),
                "post_pledge_pct": round(parse_number(item.get("Per_PostPledge")), 2),
                "lender": lender,
                "reason": str(item.get("reason_for_encumbrance") or "").strip(),
                "fetched_at": fetched_at,
            }
        )
    return rows


class BseClient:
    """HTTP client for BSE India bulk/block deals and promoter pledge endpoints."""

    def __init__(self, timeout: int = 20) -> None:
        self.timeout = timeout
        self.session = requests.Session()
        self.session.headers.update(BSE_HEADERS)

    def fetch_large_deals(self, lookback_days: int = DEFAULT_LOOKBACK_DAYS) -> list[dict]:
        """Fetch BSE Bulk Deals and Block Deals within lookback_days."""
        all_rows: list[dict] = []
        errors: list[str] = []
        for deal_type, url in (("BULK", BSE_BULK_API_URL), ("BLOCK", BSE_BLOCK_API_URL)):
            try:
                resp = self.session.get(url, timeout=self.timeout)
                if resp.status_code in (401, 403):
                    raise BseFetchError(
                        f"BSE returned HTTP {resp.status_code} for {deal_type.lower()} deals."
                    )
                resp.raise_for_status()
                all_rows.extend(_extract_bse_json_rows(resp.json(), deal_type=deal_type))
            except (requests.RequestException, ValueError, BseFetchError) as exc:
                errors.append(str(exc))

        if errors and not all_rows:
            raise BseFetchError(" | ".join(errors))
        return filter_recent_rows(all_rows, date_key="trade_date", lookback_days=lookback_days)

    def fetch_promoter_pledges(self, lookback_days: int = DEFAULT_LOOKBACK_DAYS) -> list[dict]:
        """Fetch BSE SDD promoter pledge & unpledge disclosures within lookback_days."""
        try:
            resp = self.session.get(BSE_SDD_PLEDGE_API_URL, timeout=max(self.timeout, 45))
            if resp.status_code in (401, 403):
                raise BseFetchError(
                    f"BSE returned HTTP {resp.status_code} for promoter pledge disclosures."
                )
            resp.raise_for_status()
            return _extract_bse_pledge_rows(resp.json(), lookback_days=lookback_days)
        except (requests.RequestException, ValueError, BseFetchError) as exc:
            raise BseFetchError(f"Failed fetching BSE promoter pledges: {exc}") from exc


def parse_bse_deals_csv(raw_bytes: bytes, deal_type: str = "BULK") -> list[dict]:
    """Parse a BSE bulk/block deals CSV downloaded from bseindia.com."""
    return parse_deals_csv(raw_bytes, deal_type=deal_type, exchange="BSE")


def generate_bse_demo_data(anchor_date: date | None = None) -> pd.DataFrame:
    """Build clearly labeled synthetic BSE bulk & block deal records for offline preview."""
    end = anchor_date or date.today()
    trading_days = [
        end - timedelta(days=offset)
        for offset in range(14)
        if (end - timedelta(days=offset)).weekday() < 5
    ][:10]
    trading_days.sort()

    sample_deals: list[tuple[int, str, str, str, str, str, str, int, float]] = [
        (0, "BULK", "500325", "RELIANCE", "Reliance Industries Ltd", "GOLDMAN SACHS SINGAPORE PTE", "BUY", 1850000, 1286.10),
        (0, "BLOCK", "500180", "HDFCBANK", "HDFC Bank Ltd", "SBI MUTUAL FUND", "BUY", 2100000, 1741.80),
        (0, "BULK", "543320", "ZOMATO", "Zomato Ltd", "MORGAN STANLEY ASIA SINGAPORE PTE", "BUY", 11200000, 267.50),
        (0, "BLOCK", "532540", "TCS", "Tata Consultancy Services Ltd", "GOVERNMENT PENSION FUND GLOBAL", "SELL", 580000, 4182.00),
        (1, "BULK", "532174", "ICICIBANK", "ICICI Bank Ltd", "ICICI PRUDENTIAL MUTUAL FUND", "BUY", 1950000, 1311.40),
        (1, "BLOCK", "500209", "INFY", "Infosys Ltd", "COPTHALL MAURITIUS INVESTMENT LTD", "BUY", 1250000, 1934.00),
        (2, "BULK", "532281", "HCLTECH", "HCL Technologies Ltd", "HDFC MUTUAL FUND", "BUY", 890000, 1892.50),
        (2, "BULK", "543220", "MAXHEALTH", "Max Healthcare Institute Ltd", "BNP PARIBAS FINANCIAL MARKETS", "SELL", 2400000, 1085.00),
        (3, "BLOCK", "500112", "SBIN", "State Bank of India", "ABU DHABI INVESTMENT AUTHORITY", "BUY", 2600000, 848.75),
        (3, "BULK", "532454", "BHARTIARTL", "Bharti Airtel Ltd", "NIPPON INDIA MUTUAL FUND", "BUY", 1120000, 1645.20),
        (4, "BULK", "543412", "STARHEALTH", "Star Health and Allied Insurance", "SOCIETE GENERALE", "SELL", 3100000, 512.40),
        (4, "BLOCK", "500010", "HDFCBANK", "HDFC Bank Ltd", "FIDELITY INVESTMENT TRUST", "BUY", 1450000, 1739.50),
    ]

    rows: list[dict[str, Any]] = []
    for day_offset, deal_type, sec_code, symbol, sec_name, client, side, qty, price in sample_deals:
        dt = trading_days[max(0, len(trading_days) - 1 - day_offset)]
        rows.append(
            {
                "trade_date": dt,
                "deal_type": deal_type,
                "symbol": symbol,
                "security_code": sec_code,
                "security_name": sec_name,
                "client_name": client,
                "buy_sell": side,
                "quantity": qty,
                "price": price,
                "value_cr": round((qty * price) / 1e7, 2),
                "remarks": "Sample BSE demo record",
                "fetched_at": "DEMO",
            }
        )
    return pd.DataFrame(rows)


def generate_pledge_demo_data(anchor_date: date | None = None) -> pd.DataFrame:
    """Build synthetic promoter pledge & unpledge records for offline preview."""
    end = anchor_date or date.today()
    days = [end - timedelta(days=offset) for offset in range(10) if (end - timedelta(days=offset)).weekday() < 5][:6]
    days.sort()

    samples = [
        (0, "MARKOLINES PAVEMENT TECHNOLOGIES LTD", "INE0FW001016", "SANJAY BHANUDAS PATIL", "Pledge", "Pledge Creation", 700000, 3.15, 5.45, ""),
        (0, "SOLARA ACTIVE PHARMA SCIENCES LTD", "INE624Z01016", "PRONOMZ VENTURES LLP", "Unpledge", "Pledge Release", 300000, 0.62, 3.93, ""),
        (0, "TEMBO GLOBAL INDUSTRIES LTD", "INE869Y01010", "FATEMA SHABBIR KACHWALA", "Pledge", "Pledge creation", 250000, 0.13, 6.59, "N M FINANCE & INVESTMENT"),
        (1, "HFCL LIMITED", "INE548A01028", "MN VENTURES PRIVATE LIMITED", "Pledge", "Pledge creation", 27176000, 1.78, 10.05, "BAJAJ FINANCE LIMITED"),
        (1, "HI-TECH PIPES LIMITED", "INE106T01025", "GAURAV GOYAL HUF", "Unpledge", "Margin pledge release", 125000, 0.06, 0.02, ""),
        (2, "REFEX INDUSTRIES LIMITED", "INE056I01025", "SHERISHA TECHNOLOGIES PVT LTD", "Pledge", "Pledge creation", 1909091, 1.39, 31.61, "ELLENBARRIE INDUSTRIAL GASES"),
        (2, "SIGACHI INDUSTRIES LIMITED", "INE0D0K01022", "DHARANI DEVI", "Unpledge", "Pledge Release", 3200000, 0.84, 0.0, ""),
        (3, "VVIP INFRATECH LIMITED", "INE0U2W01017", "VIBHOR TYAGI", "Pledge", "Pledge creation", 771000, 3.09, 3.09, "CSL FINANCE LIMITED"),
    ]
    rows: list[dict[str, Any]] = []
    for idx, (offset, comp, isin, prom, action, raw_type, qty, pct, post_pct, lender) in enumerate(samples):
        dt = days[max(0, len(days) - 1 - offset)]
        rows.append(
            {
                "record_id": f"DEMO-{idx}",
                "trans_date": dt,
                "disclosed_date": dt,
                "company_name": comp,
                "isin": isin,
                "promoter_name": prom,
                "action_type": action,
                "raw_trans_type": raw_type,
                "quantity": qty,
                "pct_equity": pct,
                "post_pledge_pct": post_pct,
                "lender": lender,
                "reason": "Sample demo record",
                "fetched_at": "DEMO",
            }
        )
    return pd.DataFrame(rows)
