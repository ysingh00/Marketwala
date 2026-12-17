"""Institutional investor classification and ranking analytics for NSE deals & flows."""

from __future__ import annotations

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
    return pivot.reset_index(drop=True)
