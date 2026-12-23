"""NSE India session-aware API client, CSV importer, and offline demo dataset."""

from __future__ import annotations

import time
from datetime import date, timedelta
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

NSE_HOME_URL = "https://www.nseindia.com"
NSE_DEALS_PAGE_URL = "https://www.nseindia.com/report-detail/display-bulk-and-block-deals"
NSE_PLEDGE_PAGE_URL = "https://www.nseindia.com/companies-listing/corporate-filings-pledged-data"
NSE_FII_DII_API = "https://www.nseindia.com/api/fiidiiTradeReact"
NSE_LARGE_DEALS_API = "https://www.nseindia.com/api/snapshot-capital-market-largedeal"
NSE_PLEDGE_SAST3132_API = "https://www.nseindia.com/api/corporate-pledgedata-sast3132"

DEFAULT_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/131.0.0.0 Safari/537.36"
    ),
    "Accept-Language": "en-US,en;q=0.9",
    "Accept-Encoding": "gzip, deflate",
    "Connection": "keep-alive",
}


class NseFetchError(RuntimeError):
    """Raised when NSE endpoints fail or reject requests after retries."""


def _normalize_category(raw_category: str) -> str:
    upper = raw_category.upper()
    if "FII" in upper or "FPI" in upper:
        return "FII/FPI"
    if "DII" in upper:
        return "DII"
    return raw_category.strip()


def normalize_nse_pledge_action(raw_event_type: Any) -> str:
    """Map NSE SAST Reg 31/32 eventDetailsType to Pledge, Unpledge, Invocation, or Other."""
    lower = str(raw_event_type or "").strip().lower()
    if "invok" in lower or "invoc" in lower:
        return "Invocation"
    if "release" in lower or "revok" in lower or "unpledge" in lower:
        return "Unpledge"
    if "creation" in lower or "pledge" in lower or "encumb" in lower:
        return "Pledge"
    return "Other"


def _extract_nse_pledge_rows(
    payload: Any,
    *,
    lookback_days: int = DEFAULT_LOOKBACK_DAYS,
    reference_date: date | None = None,
) -> list[dict]:
    """Normalize NSE /api/corporate-pledgedata-sast3132 response into pledge rows."""
    if not isinstance(payload, dict):
        raise NseFetchError("Unexpected payload format from NSE pledge endpoint.")

    records = payload.get("data")
    if records is None:
        return []
    if not isinstance(records, list):
        raise NseFetchError("Unexpected data list format from NSE pledge endpoint.")

    fetched_at = utc_now_iso()
    rows: list[dict] = []
    for item in records:
        if not isinstance(item, dict):
            continue
        symbol = str(item.get("symbol") or "").strip().upper()
        comp_name = str(item.get("companyName") or symbol).strip()
        display_company = f"{comp_name} ({symbol})" if symbol and symbol not in comp_name.upper() else comp_name
        raw_event = str(item.get("eventDetailsType") or "").strip()
        raw_encumb = str(item.get("eventDetailsTypeEncumb") or "").strip()
        raw_trans_type = f"{raw_event} ({raw_encumb})" if raw_encumb else (raw_event or "Unknown")

        broadcast_dt = str(item.get("broadcastdate") or "")[:11].strip()
        trans_raw = str(
            item.get("eventDetailsToDate")
            or item.get("eventDetailsFromDate")
            or broadcast_dt
            or item.get("reportingDate")
            or ""
        ).strip()
        trans_date = parse_indian_date(trans_raw)
        disclosed_date = parse_indian_date(broadcast_dt or str(item.get("reportingDate") or trans_raw))

        seq_id = item.get("seqId")
        record_id = (
            f"NSE-{seq_id}"
            if seq_id is not None
            else f"NSE-{trans_date}:{symbol}:{item.get('promoterName')}:{raw_trans_type}:{item.get('eventDetailsHolding')}"
        )

        rows.append(
            {
                "record_id": record_id,
                "trans_date": trans_date,
                "disclosed_date": disclosed_date,
                "company_name": display_company,
                "isin": symbol,
                "promoter_name": str(item.get("promoterName") or "UNKNOWN").strip(),
                "action_type": normalize_nse_pledge_action(raw_event),
                "raw_trans_type": raw_trans_type,
                "quantity": int(round(parse_number(item.get("eventDetailsHolding")))),
                "pct_equity": round(parse_number(item.get("eventDetailsPerc")), 2),
                "post_pledge_pct": round(parse_number(item.get("postEventHoldingPerc")), 2),
                "lender": str(item.get("eventDetailsEntity") or "").strip(),
                "reason": "",
                "fetched_at": fetched_at,
            }
        )
    return filter_recent_rows(
        rows,
        date_key="trans_date",
        lookback_days=lookback_days,
        reference_date=reference_date,
    )


class NseClient:
    """HTTP client that manages NSE session cookies before calling JSON APIs."""

    def __init__(self, timeout: int = 20, max_retries: int = 3) -> None:
        self.timeout = timeout
        self.max_retries = max_retries
        self.session = requests.Session()
        self.session.headers.update(DEFAULT_HEADERS)
        self._cookies_warmed = False

    def warm_cookies(self, force: bool = False, subpage_url: str = NSE_DEALS_PAGE_URL) -> None:
        """Visit NSE homepage and target report page to obtain session cookies."""
        if self._cookies_warmed and not force:
            return
        home_headers = {
            "Accept": (
                "text/html,application/xhtml+xml,application/xml;q=0.9,"
                "image/avif,image/webp,*/*;q=0.8"
            ),
            "Upgrade-Insecure-Requests": "1",
        }
        try:
            resp = self.session.get(NSE_HOME_URL, headers=home_headers, timeout=self.timeout)
            resp.raise_for_status()
            self.session.get(subpage_url, headers=home_headers, timeout=self.timeout)
            self._cookies_warmed = True
        except requests.RequestException as exc:
            raise NseFetchError(f"Unable to establish NSE session cookies: {exc}") from exc

    def _get_json(self, url: str, referer: str = NSE_DEALS_PAGE_URL) -> Any:
        last_error: Exception | None = None
        json_headers = {
            "Accept": "application/json, text/plain, */*",
            "Referer": referer,
        }
        for attempt in range(1, self.max_retries + 1):
            try:
                self.warm_cookies(force=(attempt > 1), subpage_url=referer)
                resp = self.session.get(url, headers=json_headers, timeout=self.timeout)
                if resp.status_code in (401, 403):
                    self._cookies_warmed = False
                    raise NseFetchError(
                        f"NSE returned HTTP {resp.status_code} (bot protection / session expired)."
                    )
                resp.raise_for_status()
                return resp.json()
            except (requests.RequestException, ValueError, NseFetchError) as exc:
                last_error = exc
                if attempt < self.max_retries:
                    time.sleep(1.2 * attempt)
        raise NseFetchError(f"Failed fetching {url}: {last_error}")

    def fetch_fii_dii_flows(self, lookback_days: int = DEFAULT_LOOKBACK_DAYS) -> list[dict]:
        """Fetch daily aggregate FII/FPI & DII cash trading statistics within lookback_days."""
        payload = self._get_json(NSE_FII_DII_API)
        if not isinstance(payload, list):
            raise NseFetchError("Unexpected payload format from NSE FII/DII endpoint.")

        fetched_at = utc_now_iso()
        rows: list[dict] = []
        for item in payload:
            if not isinstance(item, dict):
                continue
            rows.append(
                {
                    "trade_date": parse_indian_date(item.get("date")),
                    "category": _normalize_category(str(item.get("category", ""))),
                    "buy_value_cr": round(parse_number(item.get("buyValue")), 2),
                    "sell_value_cr": round(parse_number(item.get("sellValue")), 2),
                    "net_value_cr": round(parse_number(item.get("netValue")), 2),
                    "fetched_at": fetched_at,
                }
            )
        return filter_recent_rows(rows, date_key="trade_date", lookback_days=lookback_days)

    def fetch_large_deals(self, lookback_days: int = DEFAULT_LOOKBACK_DAYS) -> list[dict]:
        """Fetch NSE Bulk Deals and Block Deals within lookback_days."""
        payload = self._get_json(NSE_LARGE_DEALS_API)
        if not isinstance(payload, dict):
            raise NseFetchError("Unexpected payload format from NSE large deals endpoint.")

        fetched_at = utc_now_iso()
        header_date = parse_indian_date(
            payload.get("as_on_date") or payload.get("date") or payload.get("timestamp")
        )
        rows: list[dict] = []

        deal_buckets = (
            ("BULK", ("BULK_DEALS_DATA", "bulkDealsData", "BULK_DEALS")),
            ("BLOCK", ("BLOCK_DEALS_DATA", "blockDealsData", "BLOCK_DEALS")),
        )
        for deal_type, candidate_keys in deal_buckets:
            records: list[dict] = []
            for key in candidate_keys:
                maybe_list = payload.get(key)
                if isinstance(maybe_list, list):
                    records = maybe_list
                    break

            for item in records:
                if not isinstance(item, dict):
                    continue
                symbol = str(item.get("symbol") or item.get("SYMBOL") or "").strip().upper()
                if not symbol:
                    continue
                qty = int(round(parse_number(item.get("qty") or item.get("quantityTraded"))))
                price = round(
                    parse_number(
                        item.get("watp") or item.get("tradePrice") or item.get("price")
                    ),
                    2,
                )
                value_cr = round((qty * price) / 1e7, 2)
                row_date = parse_indian_date(
                    item.get("date") or item.get("dt"), fallback=date.fromisoformat(header_date)
                )
                rows.append(
                    {
                        "trade_date": row_date,
                        "deal_type": deal_type,
                        "symbol": symbol,
                        "security_code": "",
                        "security_name": str(
                            item.get("name") or item.get("securityName") or symbol
                        ).strip(),
                        "client_name": str(
                            item.get("clientName") or item.get("CLIENT_NAME") or "UNKNOWN"
                        ).strip(),
                        "buy_sell": normalize_buy_sell(item.get("buySell") or item.get("BUY_SELL")),
                        "quantity": qty,
                        "price": price,
                        "value_cr": value_cr,
                        "remarks": str(item.get("remarks") or "").strip(),
                        "fetched_at": fetched_at,
                    }
                )
        return filter_recent_rows(rows, date_key="trade_date", lookback_days=lookback_days)

    def fetch_promoter_pledges(self, lookback_days: int = DEFAULT_LOOKBACK_DAYS) -> list[dict]:
        """Fetch NSE SAST Reg 31/32 promoter pledge & release disclosures."""
        to_dt = date.today()
        from_dt = to_dt - timedelta(days=lookback_days)
        url = (
            f"{NSE_PLEDGE_SAST3132_API}?index=equities"
            f"&from_date={from_dt.strftime('%d-%m-%Y')}"
            f"&to_date={to_dt.strftime('%d-%m-%Y')}"
        )
        payload = self._get_json(url, referer=NSE_PLEDGE_PAGE_URL)
        return _extract_nse_pledge_rows(payload, lookback_days=lookback_days, reference_date=to_dt)


def parse_nse_deals_csv(raw_bytes: bytes, deal_type: str = "BULK") -> list[dict]:
    """Parse an NSE bulk/block deals CSV file downloaded manually from nseindia.com."""
    return parse_deals_csv(raw_bytes, deal_type=deal_type, exchange="NSE")


def generate_demo_data(anchor_date: date | None = None) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Build clearly labeled synthetic demo data for offline UI previewing."""
    end = anchor_date or date.today()
    trading_days = [
        end - timedelta(days=offset)
        for offset in range(14)
        if (end - timedelta(days=offset)).weekday() < 5
    ][:10]
    trading_days.sort()

    fii_net_series = [-1850.4, -920.1, 640.5, 1420.8, -2310.2, 890.0, 2145.6, -410.3, 1280.9, 1765.4]
    dii_net_series = [2120.7, 1340.2, -180.4, -540.0, 2650.9, 310.5, -890.2, 975.6, -320.1, 415.8]

    flow_rows = []
    for idx, dt in enumerate(trading_days):
        fii_net = fii_net_series[idx % len(fii_net_series)]
        dii_net = dii_net_series[idx % len(dii_net_series)]
        fii_buy = round(14200.0 + abs(fii_net) * 1.15, 2)
        fii_sell = round(fii_buy - fii_net, 2)
        dii_buy = round(11800.0 + abs(dii_net) * 1.10, 2)
        dii_sell = round(dii_buy - dii_net, 2)
        flow_rows.extend(
            [
                {
                    "trade_date": dt,
                    "category": "FII/FPI",
                    "buy_value_cr": fii_buy,
                    "sell_value_cr": fii_sell,
                    "net_value_cr": round(fii_net, 2),
                    "fetched_at": "DEMO",
                },
                {
                    "trade_date": dt,
                    "category": "DII",
                    "buy_value_cr": dii_buy,
                    "sell_value_cr": dii_sell,
                    "net_value_cr": round(dii_net, 2),
                    "fetched_at": "DEMO",
                },
            ]
        )

    sample_deals = [
        (0, "BULK", "HDFCBANK", "HDFC Bank Limited", "MORGAN STANLEY ASIA SINGAPORE PTE", "BUY", 3150000, 1742.50),
        (0, "BLOCK", "HDFCBANK", "HDFC Bank Limited", "SBI MUTUAL FUND", "BUY", 1900000, 1740.00),
        (0, "BULK", "RELIANCE", "Reliance Industries Limited", "GOLDMAN SACHS SINGAPORE PTE", "SELL", 2400000, 1285.40),
        (0, "BLOCK", "ZOMATO", "Zomato Limited", "COPTHALL MAURITIUS INVESTMENT LTD", "BUY", 14500000, 268.20),
        (0, "BULK", "ZOMATO", "Zomato Limited", "ICICI PRUDENTIAL MUTUAL FUND", "BUY", 9200000, 267.90),
        (1, "BULK", "ICICIBANK", "ICICI Bank Limited", "GOVERNMENT PENSION FUND GLOBAL", "BUY", 2850000, 1312.00),
        (1, "BLOCK", "TCS", "Tata Consultancy Services Limited", "HDFC MUTUAL FUND", "BUY", 750000, 4185.00),
        (1, "BULK", "PAYTM", "One 97 Communications Limited", "SOCIETE GENERALE", "SELL", 4200000, 912.30),
        (2, "BULK", "TRENT", "Trent Limited", "BNP PARIBAS FINANCIAL MARKETS", "BUY", 520000, 6840.00),
        (2, "BLOCK", "INFY", "Infosys Limited", "NIPPON INDIA MUTUAL FUND", "BUY", 1400000, 1935.50),
        (3, "BULK", "SUZLON", "Suzlon Energy Limited", "GRAVITON RESEARCH CAPITAL LLP", "SELL", 25000000, 64.80),
        (3, "BLOCK", "BHARTIARTL", "Bharti Airtel Limited", "ABU DHABI INVESTMENT AUTHORITY", "BUY", 2100000, 1648.00),
        (4, "BULK", "AXISBANK", "Axis Bank Limited", "CITIGROUP GLOBAL MARKETS MAURITIUS", "SELL", 2700000, 1154.25),
        (4, "BLOCK", "KOTAKBANK", "Kotak Mahindra Bank Limited", "KOTAK MAHINDRA MUTUAL FUND", "BUY", 1650000, 1790.00),
    ]

    deal_rows = []
    for day_offset, deal_type, symbol, sec_name, client, side, qty, price in sample_deals:
        dt = trading_days[max(0, len(trading_days) - 1 - day_offset)]
        deal_rows.append(
            {
                "trade_date": dt,
                "deal_type": deal_type,
                "symbol": symbol,
                "security_code": "",
                "security_name": sec_name,
                "client_name": client,
                "buy_sell": side,
                "quantity": qty,
                "price": price,
                "value_cr": round((qty * price) / 1e7, 2),
                "remarks": "Sample demo record",
                "fetched_at": "DEMO",
            }
        )

    return pd.DataFrame(flow_rows), pd.DataFrame(deal_rows)


def generate_nse_pledge_demo_data(anchor_date: date | None = None) -> pd.DataFrame:
    """Build synthetic NSE SAST promoter pledge & release records for offline preview."""
    end = anchor_date or date.today()
    days = [end - timedelta(days=offset) for offset in range(10) if (end - timedelta(days=offset)).weekday() < 5][:6]
    days.sort()

    samples = [
        (0, "Moschip Technologies Limited (MOSCHIP)", "MOSCHIP", "MAYUKA HOLDINGS PVT LTD", "Pledge", "Creation (Pledge)", 25780011, 13.21, 13.21, "INFINA FINANCE PRIVATE LTD"),
        (0, "The Ramco Cements Limited (RAMCOCEM)", "RAMCOCEM", "M/S. RAJAPALAYAM MILLS LIMITED", "Unpledge", "Release (Pledge)", 1500000, 0.63, 18.40, "AXIS TRUSTEE SERVICES LTD"),
        (1, "Camlin Fine Sciences Limited (CAMLINFINE)", "CAMLINFINE", "ASHISH SUBHASH DANDEKAR", "Pledge", "Creation (Pledge)", 1200000, 0.72, 11.55, "CATALYST TRUSTEESHIP LTD"),
        (1, "Jyoti CNC Automation Limited (JYOTICNC)", "JYOTICNC", "PARAKRAMSINH JADEJA", "Unpledge", "Release (Pledge)", 900000, 0.40, 2.15, "HDFC BANK LIMITED"),
        (2, "Zota Health Care Limited (ZOTA)", "ZOTA", "HIMANSU MUKTILAL ZOTA", "Pledge", "Creation (Pledge)", 450000, 1.74, 9.80, "BAJAJ FINANCE LIMITED"),
    ]
    rows: list[dict[str, Any]] = []
    for idx, (offset, comp, sym, prom, action, raw_type, qty, pct, post_pct, lender) in enumerate(samples):
        dt = days[max(0, len(days) - 1 - offset)]
        rows.append(
            {
                "record_id": f"NSE-DEMO-{idx}",
                "trans_date": dt,
                "disclosed_date": dt,
                "company_name": comp,
                "isin": sym,
                "promoter_name": prom,
                "action_type": action,
                "raw_trans_type": raw_type,
                "quantity": qty,
                "pct_equity": pct,
                "post_pledge_pct": post_pct,
                "lender": lender,
                "reason": "Sample NSE demo record",
                "fetched_at": "DEMO",
            }
        )
    return pd.DataFrame(rows)
