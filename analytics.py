"""Institutional investor classification and ranking analytics for NSE deals & flows."""

from __future__ import annotations

import re

import pandas as pd

FII_KEYWORDS = (
    "MAURITIUS",
    "SINGAPORE",
    "CAYMAN",
    "LUXEMBOURG",
    "MORGAN STANLEY",
    "GOLDMAN SACHS",
    "CITIGROUP",
    "SOCIETE GENERALE",
    "BNP PARIBAS",
    "MERRILL LYNCH",
    "BOFA",
    "JPMORGAN",
    "JP MORGAN",
    "NOMURA",
    "UBS",
    "FIDELITY",
    "VANGUARD",
    "BLACKROCK",
    "GOVERNMENT PENSION FUND",
    "ABU DHABI INVESTMENT",
    "GIC PRIVATE",
    "TEMASEK",
    "COPTHALL",
    "ELARA INDIA",
    "INTEGRATED CORE",
    "MACQUARIE",
    "HSBC",
    "BARCLAYS",
    "DEUTSCHE BANK",
    "CREDIT SUISSE",
    "FPI",
    "FII",
    "OFFSHORE",
    "GLOBAL MARKETS",
    "FOREIGN",
)

DII_KEYWORDS = (
    "MUTUAL FUND",
    "ASSET MANAGEMENT",
    "AMC",
    "INSURANCE",
    "LIFE INSURANCE",
    "LIC",
    "SBI ",
    "HDFC ",
    "ICICI PRUDENTIAL",
    "NIPPON INDIA",
    "KOTAK MAHINDRA",
    "ADITYA BIRLA",
    "AXIS MUTUAL",
    "UTI ",
    "MIRAE ASSET",
    "DSP ",
    "TATA MUTUAL",
    "QUANT MUTUAL",
    "MOTILAL OSWAL",
    "BANDHAN MUTUAL",
    "PROVIDENT FUND",
    "PENSION FUND",
    "BANK OF INDIA",
    "BANK OF BARODA",
    "STATE BANK OF INDIA",
)

GROUP_FII = "Likely FII / FPI"
GROUP_DII = "Likely DII (MF/Ins/Bank)"
GROUP_OTHER = "Other / Prop / HNI"

BIAS_BULLISH = "Bullish Flow"
BIAS_BEARISH = "Bearish Flow"
BIAS_MIXED_INST_BUY = "Mixed (Inst. Buy)"
BIAS_MIXED_INST_SELL = "Mixed (Inst. Sell)"
BIAS_CHURN = "Two-Way / Churn"
BIAS_NEUTRAL = "Neutral"
ALL_FLOW_BIASES = (
    BIAS_BULLISH,
    BIAS_BEARISH,
    BIAS_MIXED_INST_BUY,
    BIAS_MIXED_INST_SELL,
    BIAS_CHURN,
)


def classify_flow_bias(
    gross_value_cr: float,
    net_value_cr: float,
    fii_net_cr: float,
    dii_net_cr: float,
    imbalance_threshold: float = 0.25,
) -> tuple[str, float]:
    """Classify stock-level bulk/block deal flow bias from net-to-gross imbalance.

    Returns (bias_label, net_imbalance_pct). This measures deal-flow imbalance only,
    not a guarantee of next-day price direction.
    """
    if gross_value_cr <= 0:
        return BIAS_NEUTRAL, 0.0

    net_ratio = net_value_cr / gross_value_cr
    net_pct = round(net_ratio * 100.0, 1)

    if abs(net_ratio) >= imbalance_threshold:
        return (BIAS_BULLISH if net_value_cr > 0 else BIAS_BEARISH), net_pct

    inst_net = fii_net_cr + dii_net_cr
    if gross_value_cr > 0 and abs(inst_net) / gross_value_cr >= imbalance_threshold:
        return (BIAS_MIXED_INST_BUY if inst_net > 0 else BIAS_MIXED_INST_SELL), net_pct

    return BIAS_CHURN, net_pct


def classify_investor(client_name: str) -> str:
    """Heuristically classify an NSE bulk/block deal client name into FII, DII, or Other."""
    upper = f" {str(client_name or '').upper()} "
    if any(kw in upper for kw in DII_KEYWORDS) and "MAURITIUS" not in upper and "SINGAPORE" not in upper:
        return GROUP_DII
    if any(kw in upper for kw in FII_KEYWORDS):
        return GROUP_FII
    return GROUP_OTHER


def enrich_deals_df(deals_df: pd.DataFrame) -> pd.DataFrame:
    """Add investor classification and signed value/quantity columns to deals DataFrame."""
    if deals_df.empty:
        return deals_df.copy()

    df = deals_df.copy()
    df["investor_group"] = df["client_name"].map(classify_investor)
    sign = df["buy_sell"].map(lambda s: 1 if s == "BUY" else (-1 if s == "SELL" else 0))
    df["signed_value_cr"] = df["value_cr"] * sign
    df["signed_qty"] = df["quantity"] * sign
    df["buy_value_cr"] = df.apply(lambda r: r["value_cr"] if r["buy_sell"] == "BUY" else 0.0, axis=1)
    df["sell_value_cr"] = df.apply(lambda r: r["value_cr"] if r["buy_sell"] == "SELL" else 0.0, axis=1)
    return df


def summarize_top_stocks(deals_df: pd.DataFrame) -> pd.DataFrame:
    """Aggregate bulk & block deals per stock to rank most traded shares."""
    if deals_df.empty:
        return pd.DataFrame()

    df = enrich_deals_df(deals_df)
    df["fii_gross_cr"] = df.apply(
        lambda r: r["value_cr"] if r["investor_group"] == GROUP_FII else 0.0, axis=1
    )
    df["dii_gross_cr"] = df.apply(
        lambda r: r["value_cr"] if r["investor_group"] == GROUP_DII else 0.0, axis=1
    )
    df["fii_net_cr"] = df.apply(
        lambda r: r["signed_value_cr"] if r["investor_group"] == GROUP_FII else 0.0, axis=1
    )
    df["dii_net_cr"] = df.apply(
        lambda r: r["signed_value_cr"] if r["investor_group"] == GROUP_DII else 0.0, axis=1
    )

    def _top_clients(series: pd.Series) -> str:
        unique_names = list(dict.fromkeys(str(x) for x in series if x))
        return ", ".join(unique_names[:3])

    grouped = (
        df.groupby("symbol", as_index=False)
        .agg(
            security_code=("security_code", "first") if "security_code" in df.columns else ("symbol", lambda s: ""),
            security_name=("security_name", "first"),
            deal_count=("symbol", "count"),
            total_qty=("quantity", "sum"),
            buy_value_cr=("buy_value_cr", "sum"),
            sell_value_cr=("sell_value_cr", "sum"),
            gross_value_cr=("value_cr", "sum"),
            net_value_cr=("signed_value_cr", "sum"),
            fii_gross_cr=("fii_gross_cr", "sum"),
            dii_gross_cr=("dii_gross_cr", "sum"),
            fii_net_cr=("fii_net_cr", "sum"),
            dii_net_cr=("dii_net_cr", "sum"),
            last_trade_date=("trade_date", "max"),
            top_clients=("client_name", _top_clients),
        )
        .sort_values("gross_value_cr", ascending=False)
        .reset_index(drop=True)
    )

    numeric_cols = [
        "buy_value_cr",
        "sell_value_cr",
        "gross_value_cr",
        "net_value_cr",
        "fii_gross_cr",
        "dii_gross_cr",
        "fii_net_cr",
        "dii_net_cr",
    ]
    grouped[numeric_cols] = grouped[numeric_cols].round(2)

    bias_results = grouped.apply(
        lambda r: classify_flow_bias(
            float(r["gross_value_cr"]),
            float(r["net_value_cr"]),
            float(r["fii_net_cr"]),
            float(r["dii_net_cr"]),
        ),
        axis=1,
    )
    grouped["flow_bias"] = [res[0] for res in bias_results]
    grouped["net_imbalance_pct"] = [res[1] for res in bias_results]
    return grouped


def summarize_top_clients(deals_df: pd.DataFrame) -> pd.DataFrame:
    """Rank most active institutional / large-deal clients."""
    if deals_df.empty:
        return pd.DataFrame()

    df = enrich_deals_df(deals_df)
    grouped = (
        df.groupby(["client_name", "investor_group"], as_index=False)
        .agg(
            deal_count=("symbol", "count"),
            stocks_traded=("symbol", "nunique"),
            buy_value_cr=("buy_value_cr", "sum"),
            sell_value_cr=("sell_value_cr", "sum"),
            gross_value_cr=("value_cr", "sum"),
            net_value_cr=("signed_value_cr", "sum"),
        )
        .sort_values("gross_value_cr", ascending=False)
        .reset_index(drop=True)
    )
    for col in ("buy_value_cr", "sell_value_cr", "gross_value_cr", "net_value_cr"):
        grouped[col] = grouped[col].round(2)
    return grouped


def summarize_fii_dii_pivot(flows_df: pd.DataFrame) -> pd.DataFrame:
    """Pivot daily FII/FPI and DII flows into one row per trade_date."""
    if flows_df.empty:
        return pd.DataFrame()

    pivot = (
        flows_df.pivot_table(
            index="trade_date",
            columns="category",
            values="net_value_cr",
            aggfunc="sum",
            fill_value=0.0,
        )
        .reset_index()
        .sort_values("trade_date")
    )
    if "FII/FPI" not in pivot.columns:
        pivot["FII/FPI"] = 0.0
    if "DII" not in pivot.columns:
        pivot["DII"] = 0.0
    pivot["Combined Net (₹ Cr)"] = (pivot["FII/FPI"] + pivot["DII"]).round(2)
    pivot["FII/FPI"] = pivot["FII/FPI"].round(2)
    pivot["DII"] = pivot["DII"].round(2)
    return pivot


def _alnum_upper(text: object) -> str:
    return re.sub(r"[^A-Z0-9]", "", str(text or "").upper())


def _match_latest_pledge_flag(symbol: str, company_name: str, pledges_df: pd.DataFrame | None) -> str:
    """Return latest 30d promoter pledge/unpledge note for a symbol or 'None (30d)'."""
    if pledges_df is None or pledges_df.empty:
        return "None (30d)"

    sym_norm = _alnum_upper(symbol)
    comp_norm = _alnum_upper(company_name)
    # Match first two meaningful words (e.g. BAAZARSTYLE / GRINFRA) without trailing LTD/EQ noise
    comp_words = [
        _alnum_upper(w)
        for w in str(company_name or "").upper().split()
        if _alnum_upper(w) not in {"LIMITED", "LTD", "EQ", "NEW", "RS", "FV"}
    ]
    short_stem = "".join(comp_words[:2]) if len(comp_words) >= 2 else (comp_words[0] if comp_words else "")

    matched_mask = pledges_df["isin"].map(_alnum_upper) == sym_norm
    if comp_norm:
        comp_col = pledges_df["company_name"].map(_alnum_upper)
        matched_mask = matched_mask | (comp_col == comp_norm)
        if len(sym_norm) >= 5:
            matched_mask = matched_mask | comp_col.str.contains(sym_norm, na=False)
        if len(short_stem) >= 6:
            matched_mask = matched_mask | comp_col.str.contains(short_stem, na=False)

    hits = pledges_df[matched_mask]
    if hits.empty:
        return "None (30d)"
    latest = hits.sort_values("trans_date", ascending=False).iloc[0]
    pct_val = float(latest.get("pct_equity", 0.0) or 0.0)
    return f"{latest['action_type']} {pct_val:.2f}% ({latest['trans_date']})"


def build_buy_watchlist(
    deals_df: pd.DataFrame,
    top_stocks: pd.DataFrame,
    pledges_df: pd.DataFrame | None = None,
    max_rows: int = 10,
) -> pd.DataFrame:
    """Rank top bullish & institutional-absorption candidates with entry VWAP and pledge flags.

    Strictly reflects historical deal-flow imbalance and disclosures — not investment advice.
    """
    if top_stocks.empty or deals_df.empty:
        return pd.DataFrame()

    candidates = top_stocks[top_stocks["flow_bias"].isin((BIAS_BULLISH, BIAS_MIXED_INST_BUY))].copy()
    if candidates.empty:
        return pd.DataFrame()

    buy_deals = deals_df[deals_df["buy_sell"] == "BUY"].copy()
    vwap_map: dict[str, float] = {}
    buyers_map: dict[str, str] = {}
    buyers_note_map: dict[str, str] = {}
    if not buy_deals.empty:
        for sym, grp in buy_deals.groupby("symbol"):
            qty_sum = float(grp["quantity"].sum())
            val_sum_cr = float(grp["value_cr"].sum())
            if qty_sum > 0 and val_sum_cr > 0:
                vwap_map[str(sym)] = round((val_sum_cr * 1e7) / qty_sum, 2)
            uniq_buyers = list(dict.fromkeys(str(c) for c in grp["client_name"] if c))
            buyers_map[str(sym)] = ", ".join(uniq_buyers[:3])
            by_client = (
                grp.groupby("client_name", as_index=False)["value_cr"]
                .sum()
                .sort_values("value_cr", ascending=False)
            )
            buyer_parts = [
                f"{row['client_name']} (₹{row['value_cr']:,.2f} Cr)"
                for _, row in by_client.head(2).iterrows()
                if row["client_name"]
            ]
            if len(by_client) > 2:
                buyer_parts.append(f"+{len(by_client) - 2} more")
            buyers_note_map[str(sym)] = ", ".join(buyer_parts)

    rows: list[dict] = []
    for _, r in candidates.iterrows():
        sym = str(r["symbol"])
        inst_net = round(float(r.get("fii_net_cr", 0.0) or 0.0) + float(r.get("dii_net_cr", 0.0) or 0.0), 2)
        net_val = round(float(r["net_value_cr"]), 2)
        bias = str(r["flow_bias"])
        if bias == BIAS_BULLISH and inst_net > 0:
            setup, tier = "Strong Bullish Flow", 0
        elif bias == BIAS_BULLISH:
            setup, tier = "Bullish Flow", 1
        else:
            setup, tier = "Inst. Absorption", 2

        ltp_val = r.get("ltp")
        ltp_float = float(ltp_val) if ltp_val is not None and pd.notna(ltp_val) else None
        pct_val = r.get("pct_change")
        pct_float = float(pct_val) if pct_val is not None and pd.notna(pct_val) else None
        deal_vwap = vwap_map.get(sym)
        vs_deal = (
            round(((ltp_float - deal_vwap) / deal_vwap) * 100.0, 2)
            if ltp_float and deal_vwap and deal_vwap > 0
            else None
        )
        pledge_note = _match_latest_pledge_flag(sym, str(r.get("security_name", "")), pledges_df)

        note_parts: list[str] = []
        buyer_summary = buyers_note_map.get(sym) or buyers_map.get(sym) or str(r.get("top_clients", ""))
        if buyer_summary:
            note_parts.append(buyer_summary)
        if deal_vwap is not None:
            vwap_txt = f"Buy VWAP ₹{deal_vwap:,.2f}"
            if vs_deal is not None:
                vwap_txt += f" (LTP {vs_deal:+.1f}% vs VWAP)"
            note_parts.append(vwap_txt)
        flow_txt = f"Net {net_val:+,.2f} Cr"
        if inst_net != 0:
            flow_txt += f" (Inst. {inst_net:+,.2f} Cr)"
        note_parts.append(flow_txt)
        note_parts.append("No 30d pledge" if pledge_note == "None (30d)" else pledge_note)

        rows.append(
            {
                "_tier": tier,
                "symbol": sym,
                "security_name": str(r.get("security_name", sym)),
                "setup": setup,
                "ltp": ltp_float,
                "pct_change": pct_float,
                "move": str(r.get("move", "—") or "—"),
                "deal_vwap": deal_vwap,
                "vs_deal_pct": vs_deal,
                "net_value_cr": net_val,
                "inst_net_cr": inst_net,
                "pledge_flag": pledge_note,
                "key_buyers": buyers_map.get(sym) or str(r.get("top_clients", "")),
                "flow_note": " • ".join(note_parts),
                "last_trade_date": r.get("last_trade_date"),
            }
        )

    out = pd.DataFrame(rows).sort_values(
        ["_tier", "inst_net_cr", "net_value_cr"],
        ascending=[True, False, False],
    )
    return out.drop(columns=["_tier"]).head(max_rows).reset_index(drop=True)
