"""Full stock detail view (new browser window/tab) with 5-year price trend, deals, pledges, and fundamentals."""

from __future__ import annotations

import sqlite3
from pathlib import Path
from typing import Any
from urllib.parse import quote, urlsplit

import pandas as pd
import plotly.graph_objects as go
import requests
import streamlit as st
from plotly.subplots import make_subplots

from analytics import enrich_deals_df
from storage import load_large_deals, load_promoter_pledges

YF_HISTORY_URL = "https://query1.finance.yahoo.com/v8/finance/chart/{ticker}?range=5y&interval=1d"
_YF_HEADERS = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64)"}


def _get_app_origin() -> str:
    try:
        current_url = getattr(st.context, "url", None)
        if current_url:
            parts = urlsplit(str(current_url))
            if parts.scheme and parts.netloc:
                return f"{parts.scheme}://{parts.netloc}"
    except Exception:
        pass
    return ""


def build_stock_url(
    symbol: str,
    exchange: str = "NSE",
    *,
    security_code: str = "",
    company_name: str = "",
) -> str:
    """Build a direct URL that opens the stock's full report & 5Y trend in a new tab/window."""
    origin = _get_app_origin()
    params = [
        f"stock={quote(str(symbol or '').strip(), safe='')}",
        f"exchange={quote(str(exchange or 'NSE').strip().upper(), safe='')}",
    ]
    if str(security_code or "").strip():
        params.append(f"code={quote(str(security_code).strip(), safe='')}")
    if str(company_name or "").strip():
        params.append(f"name={quote(str(company_name).strip(), safe='')}")
    qs = "&".join(params)
    return f"{origin}/?{qs}" if origin else f"/?{qs}"


def compute_5y_metrics(df: pd.DataFrame, ticker_used: str = "") -> tuple[pd.DataFrame, dict[str, Any]]:
    """Compute 50/200 DMA, CAGR, multi-horizon returns, and trend regime."""
    if df is None or df.empty or "Close" not in df.columns:
        return pd.DataFrame(), {"status": "No price history", "ticker": ticker_used}

    out = df.dropna(subset=["Close"]).copy()
    if out.empty:
        return pd.DataFrame(), {"status": "No valid close prices", "ticker": ticker_used}

    out["date"] = pd.to_datetime(out["date"]).dt.tz_localize(None)
    out = out.sort_values("date").reset_index(drop=True)
    close = out["Close"].astype(float)
    out["DMA 50"] = close.rolling(50, min_periods=10).mean()
    out["DMA 200"] = close.rolling(200, min_periods=30).mean()

    latest_close = float(close.iloc[-1])
    first_close = float(close.iloc[0])
    start_dt = out["date"].iloc[0]
    end_dt = out["date"].iloc[-1]
    years_span = max(1, (end_dt - start_dt).days) / 365.25

    total_ret = ((latest_close - first_close) / first_close * 100.0) if first_close > 0 else 0.0
    cagr = ((latest_close / first_close) ** (1.0 / years_span) - 1.0) * 100.0 if (years_span >= 0.5 and first_close > 0 and latest_close > 0) else None

    def _horizon_ret(days: int) -> float | None:
        cutoff = end_dt - pd.Timedelta(days=days)
        sub = out[out["date"] >= cutoff]
        if len(sub) < 2 or float(sub["Close"].iloc[0]) <= 0:
            return None
        if (end_dt - sub["date"].iloc[0]).days < days * 0.75:
            return None
        base = float(sub["Close"].iloc[0])
        return round((latest_close - base) / base * 100.0, 1)

    period_high = float(out["High"].max()) if "High" in out.columns else float(close.max())
    period_low = float(out["Low"].min()) if "Low" in out.columns else float(close.min())
    pct_from_high = ((latest_close - period_high) / period_high * 100.0) if period_high > 0 else 0.0

    dma50 = float(out["DMA 50"].iloc[-1]) if pd.notna(out["DMA 50"].iloc[-1]) else None
    dma200 = float(out["DMA 200"].iloc[-1]) if pd.notna(out["DMA 200"].iloc[-1]) else None

    if dma50 is not None and dma200 is not None:
        if latest_close > dma50 and latest_close > dma200 and dma50 >= dma200:
            trend = "Strong uptrend (Above 50 & 200 DMA)"
        elif latest_close > dma200:
            trend = "Uptrend pullback (Above 200 DMA)"
        elif latest_close > dma50:
            trend = "Early recovery (Above 50 DMA)"
        else:
            trend = "Downtrend (Below 50 & 200 DMA)"
    elif dma50 is not None:
        trend = "Above 50 DMA" if latest_close >= dma50 else "Below 50 DMA"
    else:
        trend = "Short trading history"

    summary = {
        "status": "OK",
        "ticker": ticker_used,
        "start_date": start_dt.strftime("%Y-%m-%d"),
        "end_date": end_dt.strftime("%Y-%m-%d"),
        "years_covered": round(years_span, 1),
        "latest_close": round(latest_close, 2),
        "period_high": round(period_high, 2),
        "period_low": round(period_low, 2),
        "pct_from_high": round(pct_from_high, 1),
        "return_total_pct": round(total_ret, 1),
        "cagr_pct": round(cagr, 1) if cagr is not None else None,
        "return_1y_pct": _horizon_ret(365),
        "return_3y_pct": _horizon_ret(365 * 3),
        "dma50": round(dma50, 2) if dma50 is not None else None,
        "dma200": round(dma200, 2) if dma200 is not None else None,
        "trend_label": trend,
    }
    return out, summary


@st.cache_data(ttl=1800, show_spinner=False)
def fetch_5y_price_history(symbol: str, security_code: str = "") -> tuple[pd.DataFrame, dict[str, Any]]:
    """Fetch up to 5 years of daily price history via Yahoo Finance chart API (zero extra deps)."""
    candidates: list[str] = []
    sym_clean = str(symbol or "").strip().upper()
    code_clean = str(security_code or "").strip().upper()
    if sym_clean and not sym_clean.startswith("INE"):
        candidates.append(f"{sym_clean}.NS")
        candidates.append(f"{sym_clean}.BO")
    if code_clean and code_clean != sym_clean:
        candidates.append(f"{code_clean}.BO")

    if not candidates:
        return pd.DataFrame(), {"status": "No NSE/BSE ticker symbol available", "ticker": ""}

    last_err = "No Yahoo Finance data"
    for ticker in dict.fromkeys(candidates):
        try:
            resp = requests.get(
                YF_HISTORY_URL.format(ticker=ticker),
                headers=_YF_HEADERS,
                timeout=8,
            )
            if resp.status_code != 200:
                last_err = f"HTTP {resp.status_code}"
                continue
            results = ((resp.json().get("chart") or {}).get("result") or [])
            if not results:
                continue
            res0 = results[0]
            ts_list = res0.get("timestamp") or []
            quote = ((res0.get("indicators") or {}).get("quote") or [{}])[0]
            closes = quote.get("close") or []
            if not ts_list or not closes:
                continue
            df = pd.DataFrame(
                {
                    "date": pd.to_datetime(ts_list, unit="s", utc=True).tz_convert("Asia/Kolkata"),
                    "Open": quote.get("open"),
                    "High": quote.get("high"),
                    "Low": quote.get("low"),
                    "Close": closes,
                    "Volume": quote.get("volume"),
                }
            )
            return compute_5y_metrics(df, ticker_used=ticker)
        except (requests.RequestException, ValueError, KeyError, TypeError) as exc:
            last_err = f"Fetch error ({type(exc).__name__})"
    return pd.DataFrame(), {"status": last_err, "ticker": candidates[0]}


def _find_fundamentals_db() -> Path | None:
    root = Path(__file__).resolve().parent
    candidates = [
        root.parent / "job-search-2026" / "nse-bse-dashboard" / "data" / "fundamentals.db",
        root / "data" / "fundamentals.db",
    ]
    for path in candidates:
        if path.exists() and path.is_file():
            return path
    return None


@st.cache_data(ttl=300, show_spinner=False)
def _load_optional_fundamentals(symbol: str, security_code: str = "") -> dict[str, Any] | None:
    db_path = _find_fundamentals_db()
    if not db_path:
        return None
    sym = str(symbol or "").strip().upper()
    code = str(security_code or "").strip().upper()
    conn = sqlite3.connect(str(db_path), timeout=10.0)
    conn.row_factory = sqlite3.Row
    try:
        row = conn.execute(
            """
            SELECT * FROM companies
            WHERE UPPER(COALESCE(nse_symbol, '')) = ?
               OR UPPER(COALESCE(bse_code, '')) = ?
               OR UPPER(COALESCE(isin, '')) = ?
               OR (? != '' AND UPPER(COALESCE(bse_code, '')) = ?)
            LIMIT 1
            """,
            (sym, sym, sym, code, code),
        ).fetchone()
        return dict(row) if row else None
    except sqlite3.Error:
        return None
    finally:
        conn.close()


def _signed_pct_colored(val: float | None) -> str:
    if val is None or pd.isna(val):
        return "N/A"
    num = float(val)
    if num > 0:
        return f":green[{num:+.1f}%]"
    if num < 0:
        return f":red[{num:+.1f}%]"
    return "0.0%"


def _fmt(val: Any, prefix: str = "", suffix: str = "", decimals: int = 2) -> str:
    if val is None or pd.isna(val):
        return "N/A"
    return f"{prefix}{float(val):,.{decimals}f}{suffix}"


def render_stock_detail_page(
    symbol: str,
    exchange: str = "NSE",
    *,
    security_code: str = "",
    company_name: str = "",
) -> None:
    """Render the dedicated full-page stock report opened in a new browser tab/window."""
    exch = exchange.strip().upper() if exchange.strip().upper() in ("NSE", "BSE") else "NSE"
    sym_clean = symbol.strip().upper()

    # Load fundamentals first so we can resolve ISIN -> NSE symbol for pledge links
    fund = _load_optional_fundamentals(sym_clean, security_code)
    display_sym = (fund.get("nse_symbol") if fund and fund.get("nse_symbol") else sym_clean) or sym_clean
    display_name = company_name or (fund.get("company_name") if fund else "") or display_sym
    resolved_bse = security_code or (str(fund.get("bse_code") or "") if fund else "")
    resolved_isin = str(fund.get("isin") or "") if fund else (sym_clean if sym_clean.startswith("INE") else "")

    with st.container(horizontal=True, vertical_alignment="center"):
        with st.container(gap=None):
            st.title(f"{display_name} ({display_sym})", icon=":material/monitoring:", anchor=False)
            st.caption(
                f"Exchange: **{exch}** · Symbol: `{display_sym}` · "
                f"BSE Code: `{resolved_bse or '—'}` · ISIN: `{resolved_isin or '—'}`"
                + (f" · Sector: {fund.get('sector')}" if fund and fund.get("sector") else "")
            )
        home_url = f"{_get_app_origin()}/?selected_exchange={exch}" if _get_app_origin() else f"/?selected_exchange={exch}"
        st.link_button(
            "Back to dashboard",
            url=home_url,
            icon=":material/arrow_back:",
            type="secondary",
        )

    # 1. 5-Year Daily Price Trend Card
    with st.container(border=True):
        price_df, meta = fetch_5y_price_history(display_sym, resolved_bse)
        if price_df.empty:
            st.info(
                f"5-year daily price chart unavailable for **{display_sym}** ({meta.get('status')}).",
                icon=":material/show_chart:",
            )
        else:
            with st.container(horizontal=True, vertical_alignment="center"):
                with st.container(gap=None):
                    st.subheader(f"5-year price trend ({meta['ticker']})", anchor=False)
                    st.caption(
                        f"Daily close from {meta['start_date']} to {meta['end_date']} ({meta['years_covered']} yrs) · "
                        "Blue = Price · Green = 50 DMA · Amber dashed = 200 DMA"
                    )
                horizon = st.segmented_control(
                    "Horizon",
                    ["6M", "1Y", "3Y", "5Y"],
                    default="5Y",
                    required=True,
                    label_visibility="collapsed",
                    key=f"sd_horizon_{display_sym}",
                    width="content",
                )

            days_map = {"6M": 183, "1Y": 365, "3Y": 365 * 3, "5Y": 365 * 6}
            cutoff = price_df["date"].iloc[-1] - pd.Timedelta(days=days_map[str(horizon)])
            view_df = price_df[price_df["date"] >= cutoff].copy()
            if view_df.empty:
                view_df = price_df.copy()

            start_p = float(view_df["Close"].iloc[0])
            end_p = float(view_df["Close"].iloc[-1])
            h_ret = round((end_p - start_p) / start_p * 100.0, 1) if start_p > 0 else 0.0
            h_high = float(view_df["Close"].max())
            h_low = float(view_df["Close"].min())

            trend_txt = str(meta["trend_label"])
            if "Strong uptrend" in trend_txt or "Above 50 DMA" in trend_txt:
                st.markdown(f":green-badge[:material/trending_up: {trend_txt}]")
            elif "Downtrend" in trend_txt or "Below" in trend_txt:
                st.markdown(f":red-badge[:material/trending_down: {trend_txt}]")
            else:
                st.markdown(f":orange-badge[:material/swap_horiz: {trend_txt}]")

            c1, c2, c3, c4 = st.columns(4)
            c1.metric(f"{horizon} price return", _signed_pct_colored(h_ret), f"₹{start_p:,.1f} → ₹{end_p:,.1f}", delta_color="off", border=True)
            c2.metric("5Y CAGR", _signed_pct_colored(meta.get("cagr_pct")), f"5Y total: {meta['return_total_pct']:+.1f}%", delta_color="off", border=True)
            c3.metric("1Y / 3Y return", _signed_pct_colored(meta.get("return_1y_pct")), f"3Y: {_fmt(meta.get('return_3y_pct'), suffix='%', decimals=1)}", delta_color="off", border=True)
            c4.metric(f"{horizon} high / low", f"₹{h_high:,.1f}", f"Low ₹{h_low:,.1f} ({meta['pct_from_high']:+.1f}% off 5Y Hi)", delta_color="off", border=True)

            fig = make_subplots(
                rows=2,
                cols=1,
                shared_xaxes=True,
                vertical_spacing=0.04,
                row_heights=[0.74, 0.26],
            )
            fig.add_trace(
                go.Scatter(
                    x=view_df["date"],
                    y=view_df["Close"],
                    mode="lines",
                    name="Close Price",
                    line=dict(color="#2563EB", width=2.2),
                    fill="tozeroy",
                    fillcolor="rgba(37, 99, 235, 0.10)",
                ),
                row=1,
                col=1,
            )
            fig.add_trace(
                go.Scatter(
                    x=view_df["date"],
                    y=view_df["DMA 50"],
                    mode="lines",
                    name="50 DMA",
                    line=dict(color="#10B981", width=1.5),
                ),
                row=1,
                col=1,
            )
            fig.add_trace(
                go.Scatter(
                    x=view_df["date"],
                    y=view_df["DMA 200"],
                    mode="lines",
                    name="200 DMA",
                    line=dict(color="#F59E0B", width=1.6, dash="dash"),
                ),
                row=1,
                col=1,
            )
            fig.add_trace(
                go.Bar(
                    x=view_df["date"],
                    y=view_df["Volume"].fillna(0),
                    name="Volume",
                    marker_color="rgba(99, 102, 241, 0.55)",
                ),
                row=2,
                col=1,
            )
            fig.update_layout(
                height=460,
                margin=dict(l=40, r=20, t=30, b=30),
                legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0),
                hovermode="x unified",
                xaxis_rangeslider_visible=False,
            )
            fig.update_yaxes(title_text="Price (₹)", row=1, col=1)
            fig.update_yaxes(title_text="Volume", row=2, col=1)
            st.plotly_chart(fig, width="stretch")

    # 2. Fundamental Snapshot (when companion fundamentals.db is available)
    if fund:
        with st.container(border=True):
            st.subheader("Fundamental snapshot", anchor=False)
            st.caption(f"Synced from NSE/BSE/Screener (`fundamentals.db` · Last updated: {fund.get('last_synced_at') or '—'})")
            r1 = st.columns(4)
            r1[0].metric("Market cap", _fmt(fund.get("market_cap_cr"), prefix="₹", suffix=" Cr", decimals=0), border=True)
            r1[1].metric("EPS", _fmt(fund.get("eps"), prefix="₹"), border=True)
            r1[2].metric("P/E ratio", _fmt(fund.get("pe_ratio"), suffix="x"), border=True)
            r1[3].metric("P/B ratio", _fmt(fund.get("pb_ratio"), suffix="x"), border=True)

            r2 = st.columns(4)
            r2[0].metric("ROE", _fmt(fund.get("roe"), suffix="%"), border=True)
            r2[1].metric("ROCE", _fmt(fund.get("roce"), suffix="%"), border=True)
            r2[2].metric("Debt / Equity", _fmt(fund.get("debt_to_equity"), suffix="x"), border=True)
            r2[3].metric("OPM", _fmt(fund.get("opm_pct"), suffix="%"), border=True)

            r3 = st.columns(4)
            r3[0].metric("Rev growth (YoY)", _fmt(fund.get("revenue_growth_yoy"), suffix="%"), border=True)
            r3[1].metric("Profit growth (YoY)", _fmt(fund.get("net_profit_growth_yoy"), suffix="%"), border=True)
            r3[2].metric("Promoter holding", _fmt(fund.get("promoter_holding_pct"), suffix="%"), border=True)
            r3[3].metric("Promoter pledging", _fmt(fund.get("promoter_pledge_pct"), suffix="%"), border=True)

    # 3. Bulk & Block Deals Blotter for this Stock (NSE & BSE)
    deals_frames: list[pd.DataFrame] = []
    for ex in ("NSE", "BSE"):
        all_d = load_large_deals(exchange=ex)
        if not all_d.empty:
            mask = all_d["symbol"].astype(str).str.upper() == sym_clean
            if display_sym and display_sym != sym_clean:
                mask = mask | (all_d["symbol"].astype(str).str.upper() == display_sym)
            if resolved_bse:
                mask = mask | (all_d["security_code"].astype(str).str.upper() == resolved_bse.upper())
            sub = all_d[mask].copy()
            if not sub.empty:
                sub = enrich_deals_df(sub)
                sub.insert(0, "exchange", ex)
                deals_frames.append(sub)

    with st.container(border=True):
        st.subheader("Bulk & block deals history", anchor=False)
        if not deals_frames:
            st.caption("No recent NSE or BSE bulk/block deals stored for this stock.")
        else:
            d_all = pd.concat(deals_frames, ignore_index=True).sort_values(["trade_date", "value_cr"], ascending=[False, False])
            d_buy = float(d_all.loc[d_all["buy_sell"] == "BUY", "value_cr"].sum())
            d_sell = float(d_all.loc[d_all["buy_sell"] == "SELL", "value_cr"].sum())
            d_net = d_buy - d_sell
            m1, m2, m3 = st.columns(3)
            m1.metric("Total Buy Value", f"₹{d_buy:,.2f} Cr", border=True)
            m2.metric("Total Sell Value", f"₹{d_sell:,.2f} Cr", border=True)
            m3.metric("Net Deal Flow", f"₹{d_net:+,.2f} Cr", border=True)
            st.dataframe(
                d_all[["exchange", "trade_date", "deal_type", "client_name", "investor_group", "buy_sell", "quantity", "price", "value_cr"]],
                hide_index=True,
                column_config={
                    "quantity": st.column_config.NumberColumn("Quantity", format="%,d"),
                    "price": st.column_config.NumberColumn("Price (₹)", format="₹%,.2f"),
                    "value_cr": st.column_config.NumberColumn("Value (₹ Cr)", format="₹%,.2f"),
                },
                alt=f"Bulk and block deal blotter for {display_name}",
            )

    # 4. Promoter Pledges & Unpledges for this Stock
    pledge_frames: list[pd.DataFrame] = []
    for ex in ("NSE", "BSE"):
        all_p = load_promoter_pledges(exchange=ex)
        if not all_p.empty:
            mask = all_p["isin"].astype(str).str.upper() == sym_clean
            if resolved_isin:
                mask = mask | (all_p["isin"].astype(str).str.upper() == resolved_isin.upper())
            if display_sym:
                mask = mask | (all_p["isin"].astype(str).str.upper() == display_sym)
            sub_p = all_p[mask].copy()
            if not sub_p.empty:
                sub_p.insert(0, "exchange", ex)
                pledge_frames.append(sub_p)

    with st.container(border=True):
        st.subheader("Promoter pledges & unpledges", anchor=False)
        if not pledge_frames:
            st.caption("No recent NSE or BSE promoter pledge/unpledge disclosures stored for this stock.")
        else:
            p_all = pd.concat(pledge_frames, ignore_index=True).sort_values("trans_date", ascending=False)
            st.dataframe(
                p_all[["exchange", "trans_date", "promoter_name", "action_type", "quantity", "pct_equity", "post_pledge_pct", "lender"]],
                hide_index=True,
                column_config={
                    "quantity": st.column_config.NumberColumn("Shares", format="%,d"),
                    "pct_equity": st.column_config.NumberColumn("% Equity", format="%.2f%%"),
                    "post_pledge_pct": st.column_config.NumberColumn("Post-pledge %", format="%.2f%%"),
                },
                alt=f"Promoter pledge and unpledge filings for {display_name}",
            )
