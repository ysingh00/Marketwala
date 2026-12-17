"""Streamlit dashboard for NSE & BSE FII/DII Net Flows and Most Traded Bulk/Block Stocks."""

from __future__ import annotations

import os
from datetime import date, timedelta
from pathlib import Path

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from analytics import (
    ALL_FLOW_BIASES,
    BIAS_BEARISH,
    BIAS_BULLISH,
    GROUP_DII,
    GROUP_FII,
    GROUP_OTHER,
    build_buy_watchlist,
    enrich_deals_df,
    summarize_fii_dii_pivot,
    summarize_top_clients,
    summarize_top_stocks,
)
from auth import generate_temp_password
from bse_client import (
    BseClient,
    BseFetchError,
    generate_bse_demo_data,
    generate_pledge_demo_data,
    parse_bse_deals_csv,
)
from git_sync import push_app_changes_to_github, push_db_to_github
from nse_client import (
    NseClient,
    NseFetchError,
    generate_demo_data,
    generate_nse_pledge_demo_data,
    parse_nse_deals_csv,
)
from quotes import (
    attach_quotes_columns,
    build_demo_quotes,
    fetch_bse_isin_to_scrip_map,
    fetch_bse_quotes,
    fetch_nse_quotes,
)
from storage import (
    authenticate_dashboard_user,
    delete_dashboard_user,
    has_active_dashboard_users,
    list_dashboard_users,
    load_fii_dii_flows,
    load_large_deals,
    load_promoter_pledges,
    reset_dashboard_user_password,
    set_dashboard_user_active,
    upsert_dashboard_user,
    upsert_fii_dii_flows,
    upsert_large_deals,
    upsert_promoter_pledges,
)

st.set_page_config(
    page_title="NSE & BSE FII / DII Trading Dashboard",
    page_icon=":material/monitoring:",
    layout="wide",
    initial_sidebar_state="expanded",
)


def _format_cr(value: float) -> str:
    sign = "+" if value > 0 else ""
    return f"{sign}₹{value:,.2f} Cr"


def _style_price_dataframe(df: pd.DataFrame):
    """Color ▲/▼ Move and Change (%) green/red while leaving numeric formatting to column_config."""
    if df.empty:
        return df

    def _color_move(val: object) -> str:
        if val == "▲":
            return "color: #16a34a; font-weight: 700;"
        if val == "▼":
            return "color: #dc2626; font-weight: 700;"
        return ""

    def _color_pct(val: object) -> str:
        if val is None or pd.isna(val):
            return ""
        try:
            num = float(val)
        except (TypeError, ValueError):
            return ""
        if num > 0:
            return "color: #16a34a; font-weight: 600;"
        if num < 0:
            return "color: #dc2626; font-weight: 600;"
        return ""

    styled = df.style
    if "Move" in df.columns:
        styled = styled.map(_color_move, subset=["Move"])
    if "Change (%)" in df.columns:
        styled = styled.map(_color_pct, subset=["Change (%)"])
    return styled


@st.cache_data(ttl=60, show_spinner=False)
def _cached_nse_quotes(symbols: tuple[str, ...]) -> dict[str, dict]:
    return fetch_nse_quotes(symbols)


@st.cache_data(ttl=60, show_spinner=False)
def _cached_bse_quotes(codes: tuple[str, ...]) -> dict[str, dict]:
    return fetch_bse_quotes(codes)


@st.cache_data(ttl=3600, show_spinner=False)
def _cached_bse_isin_map() -> dict[str, str]:
    return fetch_bse_isin_to_scrip_map()


def _attach_deal_quotes(
    deals_df: pd.DataFrame,
    top_stocks: pd.DataFrame,
    exchange: str,
    is_demo: bool,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    if deals_df.empty and top_stocks.empty:
        return deals_df, top_stocks

    use_sec_code = (
        exchange == "BSE"
        and "security_code" in deals_df.columns
        and deals_df["security_code"].astype(str).str.strip().str.len().gt(0).any()
    )
    key_col = "security_code" if use_sec_code else "symbol"
    keys = tuple(sorted({str(v).strip() for v in deals_df[key_col] if str(v).strip()}))

    if is_demo:
        quotes_map = build_demo_quotes(keys)
    elif exchange == "NSE":
        quotes_map = _cached_nse_quotes(keys)
    else:
        quotes_map = _cached_bse_quotes(keys) if use_sec_code else _cached_nse_quotes(keys)

    return (
        attach_quotes_columns(deals_df, key_col, quotes_map),
        attach_quotes_columns(top_stocks, key_col, quotes_map),
    )


def _attach_pledge_quotes(
    pledges_df: pd.DataFrame,
    exchange: str,
    is_demo: bool,
) -> pd.DataFrame:
    if pledges_df.empty:
        return attach_quotes_columns(pledges_df, "isin", {})

    unique_ids = tuple(sorted({str(v).strip().upper() for v in pledges_df["isin"] if str(v).strip()}))
    if is_demo:
        return attach_quotes_columns(pledges_df, "isin", build_demo_quotes(unique_ids))

    if exchange == "NSE":
        quotes_map = _cached_nse_quotes(unique_ids)
        return attach_quotes_columns(pledges_df, "isin", quotes_map)

    isin_map = _cached_bse_isin_map()
    codes = tuple(sorted({isin_map[i] for i in unique_ids if i in isin_map}))
    quotes_map = _cached_bse_quotes(codes)
    return attach_quotes_columns(
        pledges_df,
        "isin",
        quotes_map,
        key_transform=lambda x: isin_map.get(x.upper(), ""),
    )


def _table_card_header(title: str, caption: str | None = None):
    """Render a consistent table card header with a right-aligned slot for Filter controls."""
    with st.container(horizontal=True, vertical_alignment="center"):
        with st.container(gap=None):
            st.subheader(title)
            if caption:
                st.caption(caption)
        return st.container(
            horizontal=True,
            horizontal_alignment="right",
            vertical_alignment="center",
            width="content",
        )


def _fetch_nse_into_db() -> tuple[int, int, list[str]]:
    client = NseClient()
    errors: list[str] = []
    flows_count = 0
    deals_count = 0

    try:
        flows = client.fetch_fii_dii_flows()
        flows_count = upsert_fii_dii_flows(flows)
    except NseFetchError as exc:
        errors.append(f"NSE FII/DII feed: {exc}")

    try:
        deals = client.fetch_large_deals()
        deals_count = upsert_large_deals(deals, exchange="NSE")
    except NseFetchError as exc:
        errors.append(f"NSE bulk/block deals feed: {exc}")

    return flows_count, deals_count, errors


def _fetch_bse_into_db() -> tuple[int, str | None]:
    client = BseClient()
    try:
        deals = client.fetch_large_deals()
        return upsert_large_deals(deals, exchange="BSE"), None
    except BseFetchError as exc:
        return 0, str(exc)


def _fetch_pledges_into_db(exchange: str, lookback_days: int = 30) -> tuple[int, str | None]:
    if exchange == "NSE":
        client = NseClient()
        try:
            pledges = client.fetch_promoter_pledges(lookback_days=lookback_days)
            return upsert_promoter_pledges(pledges, exchange="NSE"), None
        except NseFetchError as exc:
            return 0, str(exc)
    client = BseClient()
    try:
        pledges = client.fetch_promoter_pledges(lookback_days=lookback_days)
        return upsert_promoter_pledges(pledges, exchange="BSE"), None
    except BseFetchError as exc:
        return 0, str(exc)


def _is_cloud_environment() -> bool:
    """Return True when running on Streamlit Community Cloud (or forced via env var)."""
    override = os.environ.get("MARKETWALA_CLOUD_MODE", "").strip().lower()
    if override in ("1", "true", "yes"):
        return True
    if override in ("0", "false", "no"):
        return False
    if Path("/mount/src").exists() or bool(os.environ.get("STREAMLIT_SHARING_MODE")):
        return True
    try:
        if ".streamlit.app" in (st.context.url or "").lower():
            return True
    except Exception:
        pass
    return False


def _run_push_app_changes() -> None:
    """Commit and push local app changes to GitHub without modifying the market snapshot."""
    with st.spinner("Pushing app changes to GitHub & Streamlit Cloud..."):
        push_ok, push_msg = push_app_changes_to_github()

    if push_ok:
        st.sidebar.success(push_msg)
    else:
        st.sidebar.error(f"GitHub push failed: {push_msg}")


def _refresh_all_market_feeds() -> tuple[str, list[str]]:
    """Fetch NSE flows/deals, BSE deals, and 30d pledges into SQLite and clear quote caches."""
    errors: list[str] = []
    flows_count, nse_deals_count, nse_errors = _fetch_nse_into_db()
    errors.extend(nse_errors)

    bse_deals_count, bse_err = _fetch_bse_into_db()
    if bse_err:
        errors.append(f"BSE deals: {bse_err}")

    bse_pledges_count, bse_p_err = _fetch_pledges_into_db("BSE", lookback_days=30)
    if bse_p_err:
        errors.append(f"BSE pledges: {bse_p_err}")

    nse_pledges_count, nse_p_err = _fetch_pledges_into_db("NSE", lookback_days=30)
    if nse_p_err:
        errors.append(f"NSE pledges: {nse_p_err}")

    _cached_nse_quotes.clear()
    _cached_bse_quotes.clear()
    _cached_bse_isin_map.clear()

    summary = (
        f"Refreshed: {flows_count} FII/DII, {nse_deals_count} NSE & {bse_deals_count} BSE deals, "
        f"{nse_pledges_count} NSE & {bse_pledges_count} BSE pledges."
    )
    return summary, errors


def _run_refresh_and_push() -> None:
    """Fetch all NSE & BSE deals, FII/DII flows, 30d pledges, clear quote caches, and push to GitHub."""
    with st.spinner("Refreshing NSE & BSE data and pushing to GitHub..."):
        summary, errors = _refresh_all_market_feeds()
        push_ok, push_msg = push_db_to_github()

    st.sidebar.success(summary)
    if errors:
        for err in errors:
            st.sidebar.warning(err)
    if push_ok:
        st.sidebar.info(push_msg)
    else:
        st.sidebar.error(f"GitHub push failed: {push_msg}")


def _run_top_refresh(*, is_cloud: bool) -> None:
    """Refresh live market feeds (local hub) or reload live quotes/snapshot (Cloud)."""
    if is_cloud:
        _cached_nse_quotes.clear()
        _cached_bse_quotes.clear()
        _cached_bse_isin_map.clear()
        st.session_state["top_refresh_notice"] = ("Refreshed live prices and latest Cloud snapshot.", [])
        st.rerun()

    with st.spinner("Refreshing NSE & BSE feeds and live prices..."):
        summary, errors = _refresh_all_market_feeds()
    st.session_state["top_refresh_notice"] = (summary, errors)
    st.rerun()


def _render_sidebar(active_exchange: str, *, is_cloud: bool) -> bool:
    if is_cloud:
        auth_user = st.session_state.get("authenticated_user")
        if auth_user:
            st.sidebar.caption(
                f"Signed in as **{auth_user.get('display_name') or auth_user['user_id']}** (`{auth_user['user_id']}`)"
            )
            if st.sidebar.button(
                "Sign out",
                icon=":material/logout:",
                width="stretch",
                key="cloud_logout_btn",
            ):
                st.session_state.pop("authenticated_user", None)
                st.rerun()
            st.sidebar.divider()
        return False

    st.sidebar.title("Market data controls")

    if st.sidebar.button(
        "Refresh data & push to Cloud",
        icon=":material/cloud_upload:",
        type="primary",
        width="stretch",
        key="refresh_and_push_btn",
        help="Fetch latest NSE & BSE deals, FII/DII flows, 30d pledges, live prices, and push to GitHub.",
    ):
        _run_refresh_and_push()

    if st.sidebar.button(
        "Push app changes to Cloud",
        icon=":material/publish:",
        width="stretch",
        key="push_app_changes_btn",
        help="Commit and push local app, config, and test changes to GitHub so Streamlit Cloud redeploys.",
    ):
        _run_push_app_changes()

    use_demo = st.sidebar.toggle(
        "Preview with sample demo data",
        value=False,
        key="demo_mode_toggle",
        help="Shows synthetic sample data for both NSE and BSE for offline preview.",
    )

    with st.sidebar.expander("Upload Bulk / Block CSV", expanded=False):
        csv_exchange = st.segmented_control(
            "Exchange",
            options=["NSE", "BSE"],
            default=active_exchange,
            required=True,
            key="csv_exchange",
        )
        csv_deal_type = st.segmented_control(
            "Deal type",
            options=["BULK", "BLOCK"],
            default="BULK",
            required=True,
            key="csv_deal_type",
        )
        uploaded = st.file_uploader(
            f"Select {csv_exchange} CSV file",
            type=["csv"],
            key="csv_uploader",
        )
        if uploaded is not None and st.button(
            "Import CSV into database",
            icon=":material/upload:",
            width="stretch",
            key="import_csv_btn",
        ):
            try:
                parser_fn = parse_nse_deals_csv if csv_exchange == "NSE" else parse_bse_deals_csv
                rows = parser_fn(uploaded.getvalue(), deal_type=csv_deal_type)
                count = upsert_large_deals(rows, exchange=csv_exchange)
                st.success(f"Imported {count} {csv_exchange} {csv_deal_type} deal rows.")
            except Exception as exc:
                st.error(f"Could not parse CSV: {exc}")

    with st.sidebar.expander(
        "User access (Admin)",
        expanded=bool(st.session_state.get("last_provisioned_creds")),
        icon=":material/admin_panel_settings:",
        key="user_access_admin_expander",
    ):
        _render_users_admin_sidebar()

    st.sidebar.divider()
    return use_demo


def _load_active_datasets(
    exchange: str, use_demo: bool
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, bool]:
    if use_demo:
        flows_df, nse_deals_df = generate_demo_data()
        deals_df = nse_deals_df if exchange == "NSE" else generate_bse_demo_data()
        pledges_df = generate_nse_pledge_demo_data() if exchange == "NSE" else generate_pledge_demo_data()
        return flows_df, deals_df, pledges_df, True

    flows_df = load_fii_dii_flows()
    deals_df = load_large_deals(exchange=exchange)
    pledges_df = load_promoter_pledges(exchange=exchange)
    return flows_df, deals_df, pledges_df, False


def _apply_sidebar_filters(
    deals_df: pd.DataFrame, pledges_df: pd.DataFrame, exchange: str
) -> tuple[pd.DataFrame, tuple[date, date, str] | None]:
    if not deals_df.empty or not pledges_df.empty:
        st.sidebar.subheader(f"{exchange} filters")

    if deals_df.empty:
        filtered_deals = deals_df
    else:
        enriched = enrich_deals_df(deals_df)
        min_date = enriched["trade_date"].min()
        max_date = enriched["trade_date"].max()

        date_range = st.sidebar.date_input(
            "Trade date range",
            value=(min_date, max_date),
            min_value=min_date,
            max_value=max_date,
            key=f"{exchange.lower()}_date_range",
        )
        avail_deal_types = sorted(enriched["deal_type"].unique().tolist())
        deal_types = st.sidebar.pills(
            "Deal type",
            options=avail_deal_types,
            default=avail_deal_types,
            selection_mode="multi",
            key=f"{exchange.lower()}_deal_types",
        )

        if isinstance(date_range, tuple):
            if len(date_range) == 2:
                start_dt, end_dt = date_range
            elif len(date_range) == 1:
                start_dt = end_dt = date_range[0]
            else:
                start_dt, end_dt = min_date, max_date
        else:
            start_dt = end_dt = date_range

        mask = (
            (enriched["trade_date"] >= start_dt)
            & (enriched["trade_date"] <= end_dt)
            & (enriched["deal_type"].isin(list(deal_types)))
        )
        filtered_deals = enriched.loc[mask].copy()

    pledge_filter_bounds: tuple[date, date, str] | None = None
    if not pledges_df.empty:
        p_prefix = f"{exchange.lower()}_pledge"
        date_field_label = st.session_state.get(f"{p_prefix}_date_field", "Transaction date")
        date_col = "trans_date" if date_field_label == "Transaction date" else "disclosed_date"
        today = date.today()
        min_dt = pledges_df[date_col].min()
        max_dt = pledges_df[date_col].max()
        picker_min = min(min_dt, today - timedelta(days=30))
        picker_max = max(max_dt, today)
        default_start = min(max_dt, max(min_dt, today - timedelta(days=30)))
        pledge_dates = st.sidebar.date_input(
            "Promoter pledge date range",
            value=(default_start, picker_max),
            min_value=picker_min,
            max_value=picker_max,
            key=f"{p_prefix}_date_range",
        )
        if isinstance(pledge_dates, tuple):
            if len(pledge_dates) == 2:
                p_start, p_end = pledge_dates
            elif len(pledge_dates) == 1:
                p_start = p_end = pledge_dates[0]
            else:
                p_start, p_end = default_start, picker_max
        else:
            p_start = p_end = pledge_dates
        pledge_filter_bounds = (p_start, p_end, date_col)

    return filtered_deals, pledge_filter_bounds


def _render_kpis(
    flows_df: pd.DataFrame,
    filtered_deals: pd.DataFrame,
    top_stocks: pd.DataFrame,
    exchange: str,
) -> None:
    latest_fii = 0.0
    latest_dii = 0.0
    latest_flow_date = "—"
    if not flows_df.empty:
        latest_flow_date = str(flows_df["trade_date"].max())
        latest_rows = flows_df[flows_df["trade_date"] == flows_df["trade_date"].max()]
        fii_rows = latest_rows[latest_rows["category"] == "FII/FPI"]
        dii_rows = latest_rows[latest_rows["category"] == "DII"]
        if not fii_rows.empty:
            latest_fii = float(fii_rows["net_value_cr"].sum())
        if not dii_rows.empty:
            latest_dii = float(dii_rows["net_value_cr"].sum())

    total_deal_cr = float(filtered_deals["value_cr"].sum()) if not filtered_deals.empty else 0.0
    deal_count = len(filtered_deals)

    with st.container(horizontal=True):
        st.metric(
            f"Latest FII/FPI net ({latest_flow_date})",
            _format_cr(latest_fii),
            delta="Net buyer" if latest_fii >= 0 else "Net seller",
            delta_color="normal",
            border=True,
        )
        st.metric(
            f"Latest DII net ({latest_flow_date})",
            _format_cr(latest_dii),
            delta="Net buyer" if latest_dii >= 0 else "Net seller",
            delta_color="normal",
            border=True,
        )
        st.metric(
            f"Filtered {exchange} large-deal turnover",
            f"₹{total_deal_cr:,.2f} Cr",
            delta=f"{deal_count} deals",
            delta_color="off",
            border=True,
        )
        if not top_stocks.empty:
            leader = top_stocks.iloc[0]
            st.metric(
                f"Most traded {exchange} stock",
                str(leader["symbol"]),
                delta=f"₹{leader['gross_value_cr']:,.2f} Cr gross",
                delta_color="off",
                border=True,
            )
        else:
            st.metric(
                f"Most traded {exchange} stock",
                "—",
                delta="No deals matched",
                delta_color="off",
                border=True,
            )


def _render_top_bias_cards(top_stocks: pd.DataFrame, exchange: str) -> None:
    """Render side-by-side Top 5 Bullish Flow and Top 5 Bearish Flow cards."""
    specs = (
        (BIAS_BULLISH, False, f"Top 5 bullish flow ({exchange})", "Strongest net-buy deal imbalance"),
        (BIAS_BEARISH, True, f"Top 5 bearish flow ({exchange})", "Strongest net-sell deal imbalance"),
    )
    cols = st.columns(2)
    for col, (bias_label, ascending, title, subtitle) in zip(cols, specs):
        subset = (
            top_stocks[top_stocks["flow_bias"] == bias_label]
            .sort_values("net_value_cr", ascending=ascending)
            .head(5)
        )
        with col:
            with st.container(border=True):
                st.subheader(title)
                st.caption(subtitle)
                if subset.empty:
                    st.info(f"No {bias_label} stocks match the current filters.")
                else:
                    card_df = subset[
                        [
                            "symbol",
                            "ltp",
                            "pct_change",
                            "move",
                            "gross_value_cr",
                            "net_value_cr",
                            "net_imbalance_pct",
                            "top_clients",
                        ]
                    ].rename(
                        columns={
                            "symbol": "Symbol",
                            "ltp": "LTP (₹)",
                            "pct_change": "Change (%)",
                            "move": "Move",
                            "gross_value_cr": "Gross (₹ Cr)",
                            "net_value_cr": "Net (₹ Cr)",
                            "net_imbalance_pct": "Net imbalance (%)",
                            "top_clients": "Key clients",
                        }
                    )
                    st.dataframe(
                        _style_price_dataframe(card_df),
                        column_config={
                            "LTP (₹)": st.column_config.NumberColumn("LTP (₹)", format="₹%.2f"),
                            "Change (%)": st.column_config.NumberColumn("Change (%)", format="%.2f%%"),
                            "Net imbalance (%)": st.column_config.NumberColumn(
                                "Net imbalance (%)", format="%.1f%%"
                            ),
                        },
                        hide_index=True,
                        key=f"{exchange.lower()}_top5_{bias_label.lower().replace(' ', '_')}",
                        alt=f"{title} based on bulk and block deal net imbalance",
                    )


def _render_buy_watchlist(
    filtered_deals: pd.DataFrame,
    top_stocks: pd.DataFrame,
    pledges_df: pd.DataFrame,
    exchange: str,
) -> None:
    """Render data-driven buy-side watchlist from institutional bulk/block flows & 30d pledges."""
    watchlist_df = build_buy_watchlist(filtered_deals, top_stocks, pledges_df=pledges_df, max_rows=10)
    wl_prefix = f"{exchange.lower()}_watchlist"

    with st.container(border=True):
        controls = _table_card_header(
            f"Buy-side watchlist ({exchange} deal-flow screening)",
            "Ranked from net institutional buy imbalance, buy VWAP, and 30d promoter pledges — data screening only, not investment advice.",
        )
        if watchlist_df.empty:
            st.info(f"No bullish or institutional-absorption {exchange} candidates match the active date range and deal filters.")
            return

        avail_setups = list(dict.fromkeys(watchlist_df["setup"].tolist()))
        with controls.popover("Filter", icon=":material/filter_list:"):
            sel_setups = st.pills(
                "Flow setup",
                options=avail_setups,
                default=avail_setups,
                selection_mode="multi",
                key=f"{wl_prefix}_setups",
            )
            hide_extended = st.toggle(
                "Hide extended (>5% above deal VWAP)",
                value=False,
                key=f"{wl_prefix}_hide_extended",
            )
            hide_pledged = st.toggle(
                "Hide stocks with 30d pledge disclosures",
                value=False,
                key=f"{wl_prefix}_hide_pledged",
            )

        filtered_wl = watchlist_df[watchlist_df["setup"].isin(list(sel_setups))].copy()
        if hide_extended:
            filtered_wl = filtered_wl[filtered_wl["vs_deal_pct"].isna() | (filtered_wl["vs_deal_pct"] <= 5.0)]
        if hide_pledged:
            filtered_wl = filtered_wl[~filtered_wl["pledge_flag"].str.startswith("Pledge")]

        if len(filtered_wl) != len(watchlist_df):
            st.caption(f"Watchlist filter active: showing {len(filtered_wl)} of {len(watchlist_df)} candidates.")

        wl_cols = {
            "symbol": "Symbol",
            "security_name": "Company",
            "setup": "Setup",
            "ltp": "LTP (₹)",
            "pct_change": "Change (%)",
            "move": "Move",
            "deal_vwap": "Deal VWAP (₹)",
            "vs_deal_pct": "vs Deal (%)",
            "net_value_cr": "Net flow (₹ Cr)",
            "inst_net_cr": "Inst. net (₹ Cr)",
            "pledge_flag": "Pledge (30d)",
            "key_buyers": "Key buyers",
            "last_trade_date": "Deal date",
        }
        wl_view = filtered_wl[list(wl_cols.keys())].rename(columns=wl_cols)
        st.dataframe(
            _style_price_dataframe(wl_view),
            column_config={
                "LTP (₹)": st.column_config.NumberColumn("LTP (₹)", format="₹%.2f"),
                "Deal VWAP (₹)": st.column_config.NumberColumn("Deal VWAP (₹)", format="₹%.2f"),
                "Change (%)": st.column_config.NumberColumn("Change (%)", format="%.2f%%"),
                "vs Deal (%)": st.column_config.NumberColumn("vs Deal (%)", format="%.2f%%"),
            },
            hide_index=True,
            key=f"{wl_prefix}_df",
            alt=f"{exchange} buy-side stock watchlist ranked by institutional net flow, entry VWAP, and promoter pledges",
        )


def _render_top_stocks_tab(
    filtered_deals: pd.DataFrame,
    top_stocks: pd.DataFrame,
    pledges_df: pd.DataFrame,
    exchange: str,
) -> None:
    if top_stocks.empty:
        st.info(f"No {exchange} bulk or block deals match your current filters.")
        return

    _render_buy_watchlist(filtered_deals, top_stocks, pledges_df, exchange)

    chart_col1, chart_col2 = st.columns(2)

    with chart_col1:
        top_n = top_stocks.head(15).sort_values("gross_value_cr", ascending=True)
        fig_gross = go.Figure()
        fig_gross.add_trace(
            go.Bar(
                y=top_n["symbol"],
                x=top_n["buy_value_cr"],
                name="Buy (₹ Cr)",
                orientation="h",
                marker_color="#16a34a",
            )
        )
        fig_gross.add_trace(
            go.Bar(
                y=top_n["symbol"],
                x=top_n["sell_value_cr"],
                name="Sell (₹ Cr)",
                orientation="h",
                marker_color="#dc2626",
            )
        )
        fig_gross.update_layout(
            title=f"Top 15 most traded {exchange} stocks by deal value (₹ Cr)",
            barmode="stack",
            xaxis_title="Gross value (₹ Cr)",
            yaxis_title="",
            height=460,
            legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0),
            margin=dict(l=10, r=10, t=55, b=20),
        )
        st.plotly_chart(
            fig_gross,
            key=f"{exchange.lower()}_gross_chart",
            alt=f"Top 15 most traded {exchange} stocks ranked by buy and sell bulk and block deal value",
        )

    with chart_col2:
        net_sorted = (
            pd.concat(
                [
                    top_stocks.nlargest(7, "net_value_cr"),
                    top_stocks.nsmallest(7, "net_value_cr"),
                ]
            )
            .drop_duplicates(subset=["symbol"])
            .sort_values("net_value_cr")
        )
        colors = ["#16a34a" if v >= 0 else "#dc2626" for v in net_sorted["net_value_cr"]]
        fig_net = go.Figure(
            go.Bar(
                y=net_sorted["symbol"],
                x=net_sorted["net_value_cr"],
                orientation="h",
                marker_color=colors,
                text=net_sorted["net_value_cr"].map(lambda x: f"{x:+,.1f}"),
                textposition="outside",
            )
        )
        fig_net.update_layout(
            title=f"Strongest net bought vs. net sold {exchange} stocks (₹ Cr)",
            xaxis_title="Net deal value (Buy - Sell, ₹ Cr)",
            yaxis_title="",
            height=460,
            margin=dict(l=10, r=30, t=55, b=20),
        )
        st.plotly_chart(
            fig_net,
            key=f"{exchange.lower()}_net_chart",
            alt=f"Net bought versus net sold {exchange} stocks by bulk and block deal value",
        )

    _render_top_bias_cards(top_stocks, exchange)

    prefix = f"{exchange.lower()}_stocks_tbl"
    bullish_cnt = int((top_stocks["flow_bias"] == BIAS_BULLISH).sum())
    bearish_cnt = int((top_stocks["flow_bias"] == BIAS_BEARISH).sum())
    with st.container(border=True):
        controls = _table_card_header(
            f"{exchange} stock-wise institutional & large-deal ranking",
            f"Showing {len(top_stocks)} stocks • {bullish_cnt} {BIAS_BULLISH} • {bearish_cnt} {BIAS_BEARISH}",
        )
        avail_biases = [b for b in ALL_FLOW_BIASES if b in set(top_stocks["flow_bias"])]
        with controls.popover("Filter", icon=":material/filter_list:"):
            stock_query = st.text_input(
                "Filter symbol, company, or client",
                placeholder="e.g. RELIANCE or MUTUAL FUND",
                key=f"{prefix}_query",
            ).strip().upper()
            sel_biases = st.pills(
                "Deal-flow bias",
                options=avail_biases,
                default=avail_biases,
                selection_mode="multi",
                key=f"{prefix}_bias",
            )
            inst_focus = st.segmented_control(
                "Institutional activity",
                options=["All", "Has FII", "Has DII"],
                default="All",
                required=True,
                key=f"{prefix}_inst",
            )
            net_dir = st.segmented_control(
                "Net flow",
                options=["All", "Net Bought (>0)", "Net Sold (<0)"],
                default="All",
                required=True,
                key=f"{prefix}_net",
            )
            price_move = st.segmented_control(
                "Price move",
                options=["All", "▲", "▼"],
                default="All",
                required=True,
                key=f"{prefix}_move",
            )
            min_gross = st.number_input(
                "Minimum gross value (₹ Cr)",
                min_value=0.0,
                value=0.0,
                step=5.0,
                key=f"{prefix}_min_gross",
            )
            sort_col = st.selectbox(
                "Sort by",
                options=[
                    "gross_value_cr",
                    "net_value_cr",
                    "pct_change",
                    "net_imbalance_pct",
                    "buy_value_cr",
                    "sell_value_cr",
                    "deal_count",
                    "fii_gross_cr",
                    "dii_gross_cr",
                ],
                format_func=lambda c: {
                    "gross_value_cr": "Gross value (₹ Cr)",
                    "net_value_cr": "Net value (₹ Cr)",
                    "pct_change": "Day change (%)",
                    "net_imbalance_pct": "Net imbalance (%)",
                    "buy_value_cr": "Buy value (₹ Cr)",
                    "sell_value_cr": "Sell value (₹ Cr)",
                    "deal_count": "Deal count",
                    "fii_gross_cr": "Likely FII gross (₹ Cr)",
                    "dii_gross_cr": "Likely DII gross (₹ Cr)",
                }[c],
                key=f"{prefix}_sort",
            )

        filtered_stocks = top_stocks[top_stocks["flow_bias"].isin(list(sel_biases))].copy()
        if stock_query:
            filtered_stocks = filtered_stocks[
                filtered_stocks["symbol"].str.upper().str.contains(stock_query, na=False)
                | filtered_stocks["security_name"].str.upper().str.contains(stock_query, na=False)
                | filtered_stocks["top_clients"].str.upper().str.contains(stock_query, na=False)
            ]
        if inst_focus == "Has FII":
            filtered_stocks = filtered_stocks[filtered_stocks["fii_gross_cr"] > 0]
        elif inst_focus == "Has DII":
            filtered_stocks = filtered_stocks[filtered_stocks["dii_gross_cr"] > 0]
        if net_dir == "Net Bought (>0)":
            filtered_stocks = filtered_stocks[filtered_stocks["net_value_cr"] > 0]
        elif net_dir == "Net Sold (<0)":
            filtered_stocks = filtered_stocks[filtered_stocks["net_value_cr"] < 0]
        if price_move in ("▲", "▼"):
            filtered_stocks = filtered_stocks[filtered_stocks["move"] == price_move]
        if min_gross > 0:
            filtered_stocks = filtered_stocks[filtered_stocks["gross_value_cr"] >= min_gross]
        filtered_stocks = filtered_stocks.sort_values(sort_col, ascending=False)

        display_cols = {
            "symbol": "Symbol",
            "security_name": "Company",
            "ltp": "LTP (₹)",
            "pct_change": "Change (%)",
            "move": "Move",
            "flow_bias": "Flow bias",
            "net_imbalance_pct": "Net imbalance (%)",
            "deal_count": "Deals",
            "gross_value_cr": "Gross (₹ Cr)",
            "buy_value_cr": "Buy (₹ Cr)",
            "sell_value_cr": "Sell (₹ Cr)",
            "net_value_cr": "Net (₹ Cr)",
            "fii_gross_cr": "Likely FII gross (₹ Cr)",
            "dii_gross_cr": "Likely DII gross (₹ Cr)",
            "total_qty": "Total qty",
            "last_trade_date": "Latest date",
            "top_clients": "Key clients",
        }
        table_df = filtered_stocks[list(display_cols.keys())].rename(columns=display_cols)
        if len(filtered_stocks) != len(top_stocks):
            st.caption(f"Table filter active: showing {len(filtered_stocks)} of {len(top_stocks)} stocks.")

        st.dataframe(
            _style_price_dataframe(table_df),
            column_config={
                "LTP (₹)": st.column_config.NumberColumn("LTP (₹)", format="₹%.2f"),
                "Change (%)": st.column_config.NumberColumn("Change (%)", format="%.2f%%"),
                "Net imbalance (%)": st.column_config.NumberColumn(
                    "Net imbalance (%)",
                    format="%.1f%%",
                    help="Net deal value divided by gross deal value.",
                ),
            },
            hide_index=True,
            key=f"{exchange.lower()}_stocks_df",
            alt=f"{exchange} stock-wise ranking of bulk and block deals by gross, net value, and flow bias",
        )
        st.caption(
            "**Flow bias guide:** |Net|/Gross ≥ 25% indicates one-sided **Bullish Flow** or **Bearish Flow**; "
            "< 25% is **Two-Way / Churn** (or **Mixed** when FII/DII net exceeds 25% of gross). "
            "This reflects large-deal imbalance only, not a guarantee of next-day price direction."
        )

        st.download_button(
            f"Download {exchange} stock ranking CSV",
            data=table_df.to_csv(index=False).encode("utf-8"),
            file_name=f"{exchange.lower()}_most_traded_stocks.csv",
            mime="text/csv",
            icon=":material/download:",
            key=f"{exchange.lower()}_download_csv",
        )


def _render_flows_tab(flows_df: pd.DataFrame, exchange: str) -> None:
    if flows_df.empty:
        st.info("No FII/DII aggregate flow records stored yet. Click **Fetch latest NSE data** or enable demo mode.")
        return

    if exchange == "BSE":
        st.caption(
            "Daily FII/FPI and DII cash totals are reported at the combined Indian market level "
            "(NSE + BSE + MSEI). Use the **Most traded stocks** and **Clients & deal blotter** tabs "
            "for BSE-specific large deals."
        )

    pivot = summarize_fii_dii_pivot(flows_df)
    fig = go.Figure()
    fig.add_trace(
        go.Bar(
            x=pivot["trade_date"],
            y=pivot["FII/FPI"],
            name="FII / FPI net (₹ Cr)",
            marker_color="#2563eb",
        )
    )
    fig.add_trace(
        go.Bar(
            x=pivot["trade_date"],
            y=pivot["DII"],
            name="DII net (₹ Cr)",
            marker_color="#f59e0b",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=pivot["trade_date"],
            y=pivot["Combined Net (₹ Cr)"],
            name="Combined net (₹ Cr)",
            mode="lines+markers",
            line=dict(color="#111827", width=2),
        )
    )
    fig.update_layout(
        title="Daily FII/FPI vs. DII net cash market flows (₹ Cr)",
        barmode="group",
        xaxis_title="Trade date",
        yaxis_title="Net flow (₹ Cr)",
        height=440,
        legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0),
    )
    st.plotly_chart(
        fig,
        key="market_flows_chart",
        alt="Daily FII and DII net cash market flows in crore rupees over time",
    )

    with st.container(border=True):
        controls = _table_card_header(
            "Daily FII/FPI & DII breakdown",
            f"Showing {len(flows_df)} flow records",
        )
        categories = sorted(flows_df["category"].unique().tolist())
        min_dt = flows_df["trade_date"].min()
        max_dt = flows_df["trade_date"].max()

        with controls.popover("Filter", icon=":material/filter_list:"):
            sel_cats = st.pills(
                "Category",
                options=categories,
                default=categories,
                selection_mode="multi",
                key="flows_tbl_cats",
            )
            flow_dir = st.segmented_control(
                "Net flow direction",
                options=["All", "Net Buyer (>=0)", "Net Seller (<0)"],
                default="All",
                required=True,
                key="flows_tbl_dir",
            )
            if min_dt < max_dt:
                flow_dates = st.date_input(
                    "Date range",
                    value=(min_dt, max_dt),
                    min_value=min_dt,
                    max_value=max_dt,
                    key="flows_tbl_dates",
                )
            else:
                flow_dates = (min_dt, max_dt)
                st.caption(f"Only 1 trade date stored ({min_dt}).")

        filtered_flows = flows_df[flows_df["category"].isin(list(sel_cats))].copy()
        if flow_dir == "Net Buyer (>=0)":
            filtered_flows = filtered_flows[filtered_flows["net_value_cr"] >= 0]
        elif flow_dir == "Net Seller (<0)":
            filtered_flows = filtered_flows[filtered_flows["net_value_cr"] < 0]
        if isinstance(flow_dates, tuple) and len(flow_dates) == 2:
            f_start, f_end = flow_dates
        else:
            f_start = f_end = flow_dates
        filtered_flows = filtered_flows[
            (filtered_flows["trade_date"] >= f_start) & (filtered_flows["trade_date"] <= f_end)
        ]

        if len(filtered_flows) != len(flows_df):
            st.caption(f"Table filter active: showing {len(filtered_flows)} of {len(flows_df)} rows.")

        st.dataframe(
            filtered_flows.rename(
                columns={
                    "trade_date": "Date",
                    "category": "Category",
                    "buy_value_cr": "Buy (₹ Cr)",
                    "sell_value_cr": "Sell (₹ Cr)",
                    "net_value_cr": "Net (₹ Cr)",
                    "fetched_at": "Fetched at (UTC)",
                }
            ),
            hide_index=True,
            key="market_flows_df",
            alt="Daily FII and DII buy, sell, and net cash market values",
        )


def _render_clients_tab(filtered_deals: pd.DataFrame, exchange: str) -> None:
    if filtered_deals.empty:
        st.info(f"No {exchange} deals match your current filters.")
        return

    clients_df = summarize_top_clients(filtered_deals)
    fig_grp = px.pie(
        filtered_deals.groupby("investor_group", as_index=False)["value_cr"].sum(),
        names="investor_group",
        values="value_cr",
        title=f"{exchange} deal value share by investor group (heuristic)",
        hole=0.45,
    )
    fig_grp.update_layout(height=360)

    col_left, col_right = st.columns([1, 2])
    with col_left:
        st.plotly_chart(
            fig_grp,
            key=f"{exchange.lower()}_investor_share_chart",
            alt=f"Share of {exchange} bulk and block deal turnover across Likely FII, Likely DII, and Other investors",
        )
    with col_right:
        c_prefix = f"{exchange.lower()}_clients_tbl"
        with st.container(border=True):
            controls = _table_card_header(
                f"Most active {exchange} clients",
                f"{len(clients_df)} clients",
            )
            with controls.popover("Filter", icon=":material/filter_list:"):
                c_query = st.text_input(
                    "Filter client name",
                    placeholder="e.g. MUTUAL FUND or MORGAN",
                    key=f"{c_prefix}_query",
                ).strip().upper()
                c_groups = st.pills(
                    "Investor group",
                    options=[GROUP_FII, GROUP_DII, GROUP_OTHER],
                    default=[GROUP_FII, GROUP_DII, GROUP_OTHER],
                    selection_mode="multi",
                    key=f"{c_prefix}_groups",
                )
                c_net = st.segmented_control(
                    "Net flow",
                    options=["All", "Net Buyer (>0)", "Net Seller (<0)"],
                    default="All",
                    required=True,
                    key=f"{c_prefix}_net",
                )
                c_min_deals = st.number_input(
                    "Minimum deal count",
                    min_value=1,
                    value=1,
                    step=1,
                    key=f"{c_prefix}_min_deals",
                )

            filtered_clients = clients_df[clients_df["investor_group"].isin(list(c_groups))].copy()
            if c_query:
                filtered_clients = filtered_clients[
                    filtered_clients["client_name"].str.upper().str.contains(c_query, na=False)
                ]
            if c_net == "Net Buyer (>0)":
                filtered_clients = filtered_clients[filtered_clients["net_value_cr"] > 0]
            elif c_net == "Net Seller (<0)":
                filtered_clients = filtered_clients[filtered_clients["net_value_cr"] < 0]
            if c_min_deals > 1:
                filtered_clients = filtered_clients[filtered_clients["deal_count"] >= c_min_deals]

            if len(filtered_clients) != len(clients_df):
                st.caption(
                    f"Table filter active: showing {len(filtered_clients)} of {len(clients_df)} clients."
                )

            st.dataframe(
                filtered_clients.rename(
                    columns={
                        "client_name": "Client name",
                        "investor_group": "Group",
                        "deal_count": "Deals",
                        "stocks_traded": "Stocks",
                        "gross_value_cr": "Gross (₹ Cr)",
                        "net_value_cr": "Net (₹ Cr)",
                    }
                )[["Client name", "Group", "Deals", "Stocks", "Gross (₹ Cr)", "Net (₹ Cr)"]],
                hide_index=True,
                height=310,
                key=f"{exchange.lower()}_clients_df",
                alt=f"Most active {exchange} bulk and block deal clients ranked by gross turnover",
            )

    b_prefix = f"{exchange.lower()}_blotter_tbl"
    with st.container(border=True):
        controls = _table_card_header(
            f"{exchange} deal-by-deal blotter",
            f"{len(filtered_deals)} transactions",
        )
        avail_types = sorted(filtered_deals["deal_type"].unique().tolist())
        avail_sides = sorted(filtered_deals["buy_sell"].unique().tolist())
        with controls.popover("Filter", icon=":material/filter_list:"):
            b_query = st.text_input(
                "Filter symbol, scrip code, or client",
                placeholder="e.g. HDFCBANK or 500325",
                key=f"{b_prefix}_query",
            ).strip().upper()
            b_types = st.pills(
                "Deal type",
                options=avail_types,
                default=avail_types,
                selection_mode="multi",
                key=f"{b_prefix}_types",
            )
            b_sides = st.pills(
                "Side",
                options=avail_sides,
                default=avail_sides,
                selection_mode="multi",
                key=f"{b_prefix}_sides",
            )
            b_groups = st.pills(
                "Investor group",
                options=[GROUP_FII, GROUP_DII, GROUP_OTHER],
                default=[GROUP_FII, GROUP_DII, GROUP_OTHER],
                selection_mode="multi",
                key=f"{b_prefix}_groups",
            )
            b_min_val = st.number_input(
                "Minimum deal value (₹ Cr)",
                min_value=0.0,
                value=0.0,
                step=1.0,
                key=f"{b_prefix}_min_val",
            )

        blotter_df = filtered_deals[
            filtered_deals["deal_type"].isin(list(b_types))
            & filtered_deals["buy_sell"].isin(list(b_sides))
            & filtered_deals["investor_group"].isin(list(b_groups))
        ].copy()
        if b_query:
            sec_match = (
                blotter_df["security_code"].astype(str).str.upper().str.contains(b_query, na=False)
                if "security_code" in blotter_df.columns
                else False
            )
            blotter_df = blotter_df[
                blotter_df["symbol"].str.upper().str.contains(b_query, na=False)
                | blotter_df["client_name"].str.upper().str.contains(b_query, na=False)
                | sec_match
            ]
        if b_min_val > 0:
            blotter_df = blotter_df[blotter_df["value_cr"] >= b_min_val]

        if len(blotter_df) != len(filtered_deals):
            st.caption(
                f"Table filter active: showing {len(blotter_df)} of {len(filtered_deals)} transactions."
            )

        blotter_cols = {
            "trade_date": "Date",
            "deal_type": "Type",
            "symbol": "Symbol",
            "ltp": "LTP (₹)",
            "pct_change": "Change (%)",
            "move": "Move",
            "client_name": "Client name",
            "investor_group": "Group",
            "buy_sell": "Side",
            "quantity": "Quantity",
            "price": "Deal price (₹)",
            "value_cr": "Value (₹ Cr)",
        }
        if (
            "security_code" in blotter_df.columns
            and blotter_df["security_code"].astype(str).str.len().gt(0).any()
        ):
            blotter_cols = {
                "trade_date": "Date",
                "deal_type": "Type",
                "security_code": "Scrip code",
                **{k: v for k, v in blotter_cols.items() if k not in ("trade_date", "deal_type")},
            }
        blotter_view = blotter_df[list(blotter_cols.keys())].rename(columns=blotter_cols)
        st.dataframe(
            _style_price_dataframe(blotter_view),
            column_config={
                "LTP (₹)": st.column_config.NumberColumn("LTP (₹)", format="₹%.2f"),
                "Change (%)": st.column_config.NumberColumn("Change (%)", format="%.2f%%"),
                "Deal price (₹)": st.column_config.NumberColumn("Deal price (₹)", format="₹%.2f"),
            },
            hide_index=True,
            key=f"{exchange.lower()}_blotter_df",
            alt=f"Individual {exchange} bulk and block deal transactions",
        )


def _render_pledges_tab(
    pledges_df: pd.DataFrame,
    exchange: str,
    is_demo: bool,
    pledge_filter_bounds: tuple[date, date, str] | None,
) -> None:
    p_prefix = f"{exchange.lower()}_pledge"
    feed_desc = (
        "NSE SAST Reg 31/32 promoter share pledges (creations), releases, and invocations."
        if exchange == "NSE"
        else "BSE system-driven depository disclosures of promoter share pledges (creations), releases, and invocations (T+1 lag)."
    )
    st.subheader(f"Promoter pledges & unpledges ({exchange})")
    st.caption(feed_desc)

    if pledges_df.empty or pledge_filter_bounds is None:
        st.info(
            f"No {exchange} promoter pledge/unpledge data is stored locally yet. Click **Refresh data & push to Cloud** "
            "in the left sidebar or enable **Preview with sample demo data**."
        )
        return

    p_start, p_end, _ = pledge_filter_bounds
    with st.container(border=True):
        c1, c2, c3 = st.columns([1.1, 1.3, 1.6], vertical_alignment="bottom")
        with c1:
            date_field_label = st.segmented_control(
                "Date field",
                options=["Transaction date", "Disclosed date"],
                default="Transaction date",
                required=True,
                key=f"{p_prefix}_date_field",
            )
        date_col = "trans_date" if date_field_label == "Transaction date" else "disclosed_date"
        avail_actions = [
            act for act in ("Pledge", "Unpledge", "Invocation", "Other")
            if act in set(pledges_df["action_type"])
        ]
        with c2:
            sel_actions = st.pills(
                "Action",
                options=avail_actions,
                default=[act for act in avail_actions if act in ("Pledge", "Unpledge", "Invocation")] or avail_actions,
                selection_mode="multi",
                key=f"{p_prefix}_actions",
            )
        with c3:
            placeholder = "e.g. MOSCHIP, RAMCOCEM, or INFINA" if exchange == "NSE" else "e.g. MARKOLINES, SOLARA, or TATA CAPITAL"
            pledge_query = st.text_input(
                f"Search {exchange} company, promoter, or lender",
                placeholder=placeholder,
                key=f"{p_prefix}_search_query",
            ).strip().upper()

    filtered = pledges_df[
        (pledges_df[date_col] >= p_start)
        & (pledges_df[date_col] <= p_end)
        & (pledges_df["action_type"].isin(list(sel_actions)))
    ].copy()

    if pledge_query:
        filtered = filtered[
            filtered["company_name"].str.upper().str.contains(pledge_query, na=False)
            | filtered["isin"].str.upper().str.contains(pledge_query, na=False)
            | filtered["promoter_name"].str.upper().str.contains(pledge_query, na=False)
            | filtered["lender"].str.upper().str.contains(pledge_query, na=False)
        ]

    pledge_only = filtered[filtered["action_type"] == "Pledge"]
    unpledge_only = filtered[filtered["action_type"] == "Unpledge"]

    with st.container(horizontal=True):
        st.metric(
            f"{exchange} pledge events",
            f"{len(pledge_only):,}",
            delta=f"{int(pledge_only['quantity'].sum()):,} shares",
            delta_color="off",
            border=True,
        )
        st.metric(
            f"{exchange} unpledge events",
            f"{len(unpledge_only):,}",
            delta=f"{int(unpledge_only['quantity'].sum()):,} shares",
            delta_color="off",
            border=True,
        )
        st.metric(
            f"Companies pledging ({exchange})",
            f"{pledge_only['company_name'].nunique():,}",
            delta=f"Max {pledge_only['pct_equity'].max():.2f}% equity" if not pledge_only.empty else "0.00% equity",
            delta_color="off",
            border=True,
        )
        st.metric(
            f"Companies unpledging ({exchange})",
            f"{unpledge_only['company_name'].nunique():,}",
            delta=f"Max {unpledge_only['pct_equity'].max():.2f}% equity" if not unpledge_only.empty else "0.00% equity",
            delta_color="off",
            border=True,
        )

    if filtered.empty:
        st.info(f"No {exchange} pledge or unpledge disclosures match your selected date range and filters.")
        return

    c_left, c_right = st.columns(2)
    chart_specs = (
        (c_left, pledge_only, f"Top 10 {exchange} companies by promoter pledge (% equity)", "#dc2626", f"{p_prefix}_top_chart"),
        (c_right, unpledge_only, f"Top 10 {exchange} companies by promoter unpledge (% equity)", "#16a34a", f"{p_prefix}_unpledge_top_chart"),
    )
    for col, sub_df, chart_title, color_hex, chart_key in chart_specs:
        with col:
            if sub_df.empty:
                st.info(f"No {chart_title.lower()} records in this range.")
            else:
                agg = (
                    sub_df.groupby("company_name", as_index=False)
                    .agg(pct_equity=("pct_equity", "sum"), quantity=("quantity", "sum"))
                    .nlargest(10, "pct_equity")
                    .sort_values("pct_equity", ascending=True)
                )
                fig = go.Figure(
                    go.Bar(
                        y=agg["company_name"].str.slice(0, 34),
                        x=agg["pct_equity"],
                        orientation="h",
                        marker_color=color_hex,
                        text=agg["pct_equity"].map(lambda v: f"{v:.2f}%"),
                        textposition="outside",
                    )
                )
                fig.update_layout(
                    title=chart_title,
                    xaxis_title="Shares (% of total equity)",
                    yaxis_title="",
                    height=400,
                    margin=dict(l=10, r=35, t=50, b=20),
                )
                st.plotly_chart(fig, key=chart_key, alt=chart_title)

    with st.container(border=True):
        controls = _table_card_header(
            f"{exchange} promoter pledge & unpledge disclosures",
            f"Showing {len(filtered)} filings ({p_start} to {p_end})",
        )
        with controls.popover("Filter", icon=":material/filter_list:"):
            tbl_actions = st.pills(
                "Action",
                options=avail_actions,
                default=list(sel_actions),
                selection_mode="multi",
                key=f"{p_prefix}_tbl_actions",
            )
            tbl_min_pct = st.number_input(
                "Minimum % of equity",
                min_value=0.0,
                value=0.0,
                step=0.1,
                key=f"{p_prefix}_tbl_min_pct",
            )
            tbl_query = st.text_input(
                "Filter company, promoter, or lender",
                placeholder="e.g. MOSCHIP or BAJAJ",
                key=f"{p_prefix}_tbl_query",
            ).strip().upper()
            tbl_sort = st.selectbox(
                "Sort by",
                options=["trans_date", "disclosed_date", "pct_equity", "quantity", "post_pledge_pct"],
                format_func=lambda c: {
                    "trans_date": "Transaction date",
                    "disclosed_date": "Disclosed date",
                    "pct_equity": "% of equity",
                    "quantity": "Shares quantity",
                    "post_pledge_pct": "Post-pledge %",
                }[c],
                key=f"{p_prefix}_tbl_sort",
            )

        tbl_df = filtered[filtered["action_type"].isin(list(tbl_actions))].copy()
        if tbl_min_pct > 0:
            tbl_df = tbl_df[tbl_df["pct_equity"] >= tbl_min_pct]
        if tbl_query:
            tbl_df = tbl_df[
                tbl_df["company_name"].str.upper().str.contains(tbl_query, na=False)
                | tbl_df["promoter_name"].str.upper().str.contains(tbl_query, na=False)
                | tbl_df["lender"].str.upper().str.contains(tbl_query, na=False)
            ]
        tbl_df = tbl_df.sort_values(tbl_sort, ascending=False)
        tbl_df = _attach_pledge_quotes(tbl_df, exchange, is_demo)

        if len(tbl_df) != len(filtered):
            st.caption(f"Table filter active: showing {len(tbl_df)} of {len(filtered)} filings.")

        id_col_label = "Symbol" if exchange == "NSE" else "ISIN"
        display_map = {
            "trans_date": "Trans date",
            "disclosed_date": "Disclosed date",
            "company_name": "Company",
            "isin": id_col_label,
            "ltp": "LTP (₹)",
            "pct_change": "Change (%)",
            "move": "Move",
            "promoter_name": "Promoter",
            "action_type": "Action",
            "raw_trans_type": "Transaction type",
            "quantity": "Shares",
            "pct_equity": "% Equity",
            "post_pledge_pct": "Post-pledge %",
            "lender": "Lender / Entity",
        }
        out_df = tbl_df[list(display_map.keys())].rename(columns=display_map)
        st.dataframe(
            _style_price_dataframe(out_df),
            column_config={
                "LTP (₹)": st.column_config.NumberColumn("LTP (₹)", format="₹%.2f"),
                "Change (%)": st.column_config.NumberColumn("Change (%)", format="%.2f%%"),
                "% Equity": st.column_config.NumberColumn("% Equity", format="%.2f%%"),
                "Post-pledge %": st.column_config.NumberColumn("Post-pledge %", format="%.2f%%"),
            },
            hide_index=True,
            key=f"{p_prefix}_df",
            alt=f"{exchange} promoter pledge and unpledge disclosures filtered by date range and action",
        )
        st.download_button(
            f"Download {exchange} Pledge & Unpledge CSV",
            data=out_df.to_csv(index=False).encode("utf-8"),
            file_name=f"{exchange.lower()}_promoter_pledges_unpledges.csv",
            mime="text/csv",
            icon=":material/download:",
            key=f"{p_prefix}_download_csv",
        )


def _render_login_gate() -> None:
    """Render a centered login window on Cloud before showing any dashboard data."""
    _, center_col, _ = st.columns([1, 1.35, 1])
    with center_col:
        with st.container(border=True):
            st.title("Sign in to dashboard")
            st.caption(
                "Enter the user ID and password given by your administrator to access live NSE & BSE market insights."
            )
            if not has_active_dashboard_users():
                st.warning(
                    "No active user accounts are configured yet. Create a user login in the Local Hub "
                    "User access (Admin) tab and push the database to Streamlit Cloud.",
                    title="No active users configured",
                )
            with st.form("cloud_login_form", border=False):
                login_id = st.text_input(
                    "User ID",
                    placeholder="Enter your user ID",
                    autocomplete="username",
                    key="login_user_id",
                )
                login_pw = st.text_input(
                    "Password",
                    type="password",
                    placeholder="Enter your password",
                    autocomplete="current-password",
                    key="login_password",
                )
                submitted = st.form_submit_button(
                    "Sign in",
                    type="primary",
                    icon=":material/login:",
                    width="stretch",
                )
            if submitted:
                user = authenticate_dashboard_user(login_id, login_pw)
                if user is not None:
                    st.session_state["authenticated_user"] = user
                    st.session_state.pop("login_password", None)
                    st.rerun()
                st.error(
                    "Invalid user ID or password, or the account is disabled.",
                    title="Sign-in failed",
                )


def _render_users_admin_sidebar() -> None:
    """Render compact user provisioning & management controls inside the Local Hub sidebar."""
    if st.button(
        "Push user accounts to Cloud",
        icon=":material/cloud_upload:",
        type="primary",
        width="stretch",
        key="push_users_to_cloud_btn",
        help="Commit and push data/nse_dashboard.db (with updated logins) to GitHub so Streamlit Cloud updates.",
    ):
        with st.spinner("Pushing user accounts to GitHub & Cloud..."):
            push_ok, push_msg = push_db_to_github(
                commit_message="Update dashboard user accounts",
                pushed_message="Pushed user accounts to GitHub; Streamlit Cloud will redeploy shortly.",
            )
        if push_ok:
            st.success(push_msg)
        else:
            st.error(f"GitHub push failed: {push_msg}", title="Push failed")

    creds = st.session_state.get("last_provisioned_creds")
    if creds:
        st.success(
            f"Share credentials with {creds['display_name']}:",
            title="Login ready to share",
        )
        st.code(
            f"App URL: https://marketwala-ypvlb9anp5hzybhccfdlpy.streamlit.app/\n"
            f"User ID: {creds['user_id']}\n"
            f"Password: {creds['password']}",
            language="text",
        )
        if st.button("Hide preview", key="clear_creds_preview_btn", width="stretch"):
            st.session_state.pop("last_provisioned_creds", None)
            st.rerun()

    with st.form("admin_create_user_form", clear_on_submit=True, border=True):
        st.caption("Create or update user login")
        new_user_id = st.text_input(
            "User ID",
            placeholder="e.g. client01 or rahul",
            key="admin_new_user_id",
        )
        new_display_name = st.text_input(
            "Display name (optional)",
            placeholder="e.g. Rahul Sharma",
            key="admin_new_display_name",
        )
        new_password = st.text_input(
            "Password (blank = random)",
            type="password",
            placeholder="Min 6 chars or leave blank",
            key="admin_new_password",
        )
        create_submitted = st.form_submit_button(
            "Create / update user",
            type="primary",
            icon=":material/person_add:",
            width="stretch",
        )
    if create_submitted:
        chosen_pw = new_password.strip() if new_password.strip() else generate_temp_password()
        try:
            saved_id = upsert_dashboard_user(
                new_user_id,
                chosen_pw,
                display_name=new_display_name,
            )
        except ValueError as exc:
            st.error(str(exc), title="Could not create user")
        else:
            st.session_state["last_provisioned_creds"] = {
                "user_id": saved_id,
                "display_name": new_display_name.strip() or saved_id,
                "password": chosen_pw,
            }
            st.rerun()

    users_df = list_dashboard_users()
    st.caption(f"Configured users ({len(users_df)})")
    if users_df.empty:
        st.info("No user logins yet. Create one above, then click Push user accounts to Cloud.")
    else:
        users_view = pd.DataFrame(
            {
                "User ID": users_df["user_id"],
                "Name": users_df["display_name"],
                "Status": users_df["is_active"].map(lambda active: "Active" if active else "Disabled"),
            }
        )
        st.dataframe(
            users_view,
            hide_index=True,
            key="admin_users_df",
            alt="Configured dashboard user accounts without password hashes",
        )

        user_ids = users_df["user_id"].tolist()
        selected_uid = st.selectbox("Select user", options=user_ids, key="admin_manage_uid")
        is_currently_active = bool(
            users_df.loc[users_df["user_id"] == selected_uid, "is_active"].iloc[0]
        )
        reset_pw = st.text_input(
            "New password (blank = random)",
            type="password",
            placeholder="Min 6 chars or blank",
            key="admin_reset_pw",
        )
        if st.button("Reset password", icon=":material/key:", key="admin_reset_pw_btn", width="stretch"):
            chosen_reset = reset_pw.strip() if reset_pw.strip() else generate_temp_password()
            try:
                if reset_dashboard_user_password(selected_uid, chosen_reset):
                    st.session_state["last_provisioned_creds"] = {
                        "user_id": selected_uid,
                        "display_name": selected_uid,
                        "password": chosen_reset,
                    }
                    st.rerun()
            except ValueError as exc:
                st.error(str(exc), title="Password reset failed")

        col_toggle, col_del = st.columns(2)
        with col_toggle:
            toggle_label = "Disable" if is_currently_active else "Enable"
            if st.button(toggle_label, key="admin_toggle_active_btn", width="stretch"):
                set_dashboard_user_active(selected_uid, not is_currently_active)
                st.rerun()
        with col_del:
            if st.button("Delete", icon=":material/delete:", key="admin_delete_uid_btn", width="stretch"):
                delete_dashboard_user(selected_uid)
                if (st.session_state.get("last_provisioned_creds") or {}).get("user_id") == selected_uid:
                    st.session_state.pop("last_provisioned_creds", None)
                st.rerun()

    st.caption(
        "Salted PBKDF2-SHA256 hashes are synced in data/nse_dashboard.db (public repo — use unique passwords)."
    )


def main() -> None:
    is_cloud = _is_cloud_environment()
    if is_cloud and not st.session_state.get("authenticated_user"):
        _render_login_gate()
        return

    with st.container(horizontal=True, vertical_alignment="center"):
        with st.container(gap=None):
            st.title("FII / DII most-traded shares dashboard")
            st.caption(
                "Switch between NSE and BSE to explore Bulk & Block Deals alongside daily FII/DII cash flows."
            )
        with st.container(horizontal=True, vertical_alignment="bottom", width="content"):
            exchange = st.segmented_control(
                "Select exchange",
                options=["NSE", "BSE"],
                default="NSE",
                required=True,
                key="selected_exchange",
                bind="query-params",
                width="content",
            )
            if st.button(
                "Refresh data",
                icon=":material/refresh:",
                key="top_refresh_btn",
                help="Fetch latest NSE & BSE deals, FII/DII flows, 30d pledges, and live prices"
                if not is_cloud
                else "Refresh live share prices and reload latest snapshot",
            ):
                _run_top_refresh(is_cloud=is_cloud)

    refresh_notice = st.session_state.pop("top_refresh_notice", None)
    if refresh_notice:
        notice_msg, notice_errors = refresh_notice
        st.success(notice_msg)
        for err in notice_errors:
            st.warning(err)

    use_demo = _render_sidebar(exchange, is_cloud=is_cloud)
    flows_df, deals_df, pledges_df, is_demo = _load_active_datasets(exchange, use_demo)

    if is_demo:
        st.warning(
            f"Displaying synthetic {exchange} sample data for UI preview. "
            "Turn off Preview with sample demo data and fetch live feeds or upload a CSV for real figures.",
            title="Demo mode active",
        )

    if flows_df.empty and deals_df.empty and pledges_df.empty:
        if is_cloud:
            st.info(f"No {exchange} data snapshot is currently available.")
        else:
            st.info(
                f"No {exchange} data is stored locally yet. Click **Refresh data & push to Cloud** "
                "in the left sidebar, upload a CSV, or enable **Preview with sample demo data**."
            )
        return

    filtered_deals, pledge_filter_bounds = _apply_sidebar_filters(deals_df, pledges_df, exchange)
    top_stocks = summarize_top_stocks(filtered_deals)
    filtered_deals, top_stocks = _attach_deal_quotes(filtered_deals, top_stocks, exchange, is_demo)

    _render_kpis(flows_df, filtered_deals, top_stocks, exchange)

    tab_stocks, tab_flows, tab_clients, tab_pledges = st.tabs(
        [
            f"Most traded stocks ({exchange})",
            "FII / DII net flows",
            f"Clients & deal blotter ({exchange})",
            f"Promoter pledges ({exchange})",
        ]
    )
    with tab_stocks:
        _render_top_stocks_tab(filtered_deals, top_stocks, pledges_df, exchange)
    with tab_flows:
        _render_flows_tab(flows_df, exchange)
    with tab_clients:
        _render_clients_tab(filtered_deals, exchange)
    with tab_pledges:
        _render_pledges_tab(pledges_df, exchange, is_demo, pledge_filter_bounds)


if __name__ == "__main__":
    main()
