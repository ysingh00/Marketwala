"""SQLite persistence layer for NSE & BSE FII/DII flows and bulk/block deals."""

from __future__ import annotations

import sqlite3
from pathlib import Path
from typing import Iterable

import pandas as pd

DEFAULT_DB_PATH = Path(__file__).resolve().parent / "data" / "nse_dashboard.db"

_EXCHANGE_TABLES = {
    "NSE": "large_deals",
    "BSE": "bse_large_deals",
}

_PLEDGE_TABLES = {
    "BSE": "promoter_pledges",
    "NSE": "nse_promoter_pledges",
}


def get_connection(db_path: Path = DEFAULT_DB_PATH) -> sqlite3.Connection:
    """Open a SQLite connection and ensure schema tables exist."""
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(db_path))
    conn.execute("PRAGMA journal_mode=WAL;")
    _init_schema(conn)
    return conn


def _init_schema(conn: sqlite3.Connection) -> None:
    conn.executescript(
        """
        CREATE TABLE IF NOT EXISTS fii_dii_flows (
            trade_date TEXT NOT NULL,
            category TEXT NOT NULL,
            buy_value_cr REAL NOT NULL,
            sell_value_cr REAL NOT NULL,
            net_value_cr REAL NOT NULL,
            fetched_at TEXT NOT NULL,
            PRIMARY KEY (trade_date, category)
        );

        CREATE TABLE IF NOT EXISTS large_deals (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            trade_date TEXT NOT NULL,
            deal_type TEXT NOT NULL,
            symbol TEXT NOT NULL,
            security_code TEXT DEFAULT '',
            security_name TEXT NOT NULL,
            client_name TEXT NOT NULL,
            buy_sell TEXT NOT NULL,
            quantity INTEGER NOT NULL,
            price REAL NOT NULL,
            value_cr REAL NOT NULL,
            remarks TEXT DEFAULT '',
            fetched_at TEXT NOT NULL,
            UNIQUE (trade_date, deal_type, symbol, client_name, buy_sell, quantity, price)
        );

        CREATE TABLE IF NOT EXISTS bse_large_deals (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            trade_date TEXT NOT NULL,
            deal_type TEXT NOT NULL,
            symbol TEXT NOT NULL,
            security_code TEXT DEFAULT '',
            security_name TEXT NOT NULL,
            client_name TEXT NOT NULL,
            buy_sell TEXT NOT NULL,
            quantity INTEGER NOT NULL,
            price REAL NOT NULL,
            value_cr REAL NOT NULL,
            remarks TEXT DEFAULT '',
            fetched_at TEXT NOT NULL,
            UNIQUE (trade_date, deal_type, symbol, client_name, buy_sell, quantity, price)
        );

        CREATE TABLE IF NOT EXISTS promoter_pledges (
            record_id TEXT PRIMARY KEY,
            trans_date TEXT NOT NULL,
            disclosed_date TEXT NOT NULL,
            company_name TEXT NOT NULL,
            isin TEXT NOT NULL,
            promoter_name TEXT NOT NULL,
            action_type TEXT NOT NULL,
            raw_trans_type TEXT NOT NULL,
            quantity INTEGER NOT NULL,
            pct_equity REAL NOT NULL,
            post_pledge_pct REAL NOT NULL,
            lender TEXT DEFAULT '',
            reason TEXT DEFAULT '',
            fetched_at TEXT NOT NULL
        );

        CREATE TABLE IF NOT EXISTS nse_promoter_pledges (
            record_id TEXT PRIMARY KEY,
            trans_date TEXT NOT NULL,
            disclosed_date TEXT NOT NULL,
            company_name TEXT NOT NULL,
            isin TEXT NOT NULL,
            promoter_name TEXT NOT NULL,
            action_type TEXT NOT NULL,
            raw_trans_type TEXT NOT NULL,
            quantity INTEGER NOT NULL,
            pct_equity REAL NOT NULL,
            post_pledge_pct REAL NOT NULL,
            lender TEXT DEFAULT '',
            reason TEXT DEFAULT '',
            fetched_at TEXT NOT NULL
        );

        CREATE INDEX IF NOT EXISTS idx_large_deals_date ON large_deals(trade_date);
        CREATE INDEX IF NOT EXISTS idx_large_deals_symbol ON large_deals(symbol);
        CREATE INDEX IF NOT EXISTS idx_bse_deals_date ON bse_large_deals(trade_date);
        CREATE INDEX IF NOT EXISTS idx_bse_deals_symbol ON bse_large_deals(symbol);
        CREATE INDEX IF NOT EXISTS idx_pledges_trans_date ON promoter_pledges(trans_date);
        CREATE INDEX IF NOT EXISTS idx_pledges_action ON promoter_pledges(action_type);
        CREATE INDEX IF NOT EXISTS idx_nse_pledges_trans_date ON nse_promoter_pledges(trans_date);
        CREATE INDEX IF NOT EXISTS idx_nse_pledges_action ON nse_promoter_pledges(action_type);
        """
    )
    # Safely migrate pre-existing large_deals tables created before security_code was added.
    cols = {row[1] for row in conn.execute("PRAGMA table_info(large_deals)").fetchall()}
    if "security_code" not in cols:
        conn.execute("ALTER TABLE large_deals ADD COLUMN security_code TEXT DEFAULT '';")
    conn.commit()


def _resolve_deals_table(exchange: str) -> str:
    key = exchange.strip().upper()
    if key not in _EXCHANGE_TABLES:
        raise ValueError(f"Unsupported exchange: {exchange}")
    return _EXCHANGE_TABLES[key]


def _resolve_pledges_table(exchange: str) -> str:
    key = exchange.strip().upper()
    if key not in _PLEDGE_TABLES:
        raise ValueError(f"Unsupported exchange: {exchange}")
    return _PLEDGE_TABLES[key]


def upsert_fii_dii_flows(rows: Iterable[dict], db_path: Path = DEFAULT_DB_PATH) -> int:
    """Insert or update daily aggregate FII/DII flow rows. Returns row count written."""
    row_list = list(rows)
    if not row_list:
        return 0
    with get_connection(db_path) as conn:
        conn.executemany(
            """
            INSERT INTO fii_dii_flows (
                trade_date, category, buy_value_cr, sell_value_cr, net_value_cr, fetched_at
            ) VALUES (
                :trade_date, :category, :buy_value_cr, :sell_value_cr, :net_value_cr, :fetched_at
            )
            ON CONFLICT(trade_date, category) DO UPDATE SET
                buy_value_cr = excluded.buy_value_cr,
                sell_value_cr = excluded.sell_value_cr,
                net_value_cr = excluded.net_value_cr,
                fetched_at = excluded.fetched_at
            """,
            row_list,
        )
        conn.commit()
    return len(row_list)


def upsert_large_deals(
    rows: Iterable[dict],
    db_path: Path = DEFAULT_DB_PATH,
    exchange: str = "NSE",
) -> int:
    """Insert or update daily bulk/block deal rows for NSE or BSE."""
    table = _resolve_deals_table(exchange)
    row_list = [{**row, "security_code": row.get("security_code", "")} for row in rows]
    if not row_list:
        return 0
    with get_connection(db_path) as conn:
        conn.executemany(
            f"""
            INSERT INTO {table} (
                trade_date, deal_type, symbol, security_code, security_name, client_name,
                buy_sell, quantity, price, value_cr, remarks, fetched_at
            ) VALUES (
                :trade_date, :deal_type, :symbol, :security_code, :security_name, :client_name,
                :buy_sell, :quantity, :price, :value_cr, :remarks, :fetched_at
            )
            ON CONFLICT(trade_date, deal_type, symbol, client_name, buy_sell, quantity, price)
            DO UPDATE SET
                security_code = excluded.security_code,
                security_name = excluded.security_name,
                value_cr = excluded.value_cr,
                remarks = excluded.remarks,
                fetched_at = excluded.fetched_at
            """,
            row_list,
        )
        conn.commit()
    return len(row_list)


def load_fii_dii_flows(db_path: Path = DEFAULT_DB_PATH) -> pd.DataFrame:
    """Load stored FII/DII flows sorted descending by date."""
    if not db_path.exists():
        return pd.DataFrame()
    with get_connection(db_path) as conn:
        df = pd.read_sql_query(
            """
            SELECT trade_date, category, buy_value_cr, sell_value_cr, net_value_cr, fetched_at
            FROM fii_dii_flows
            ORDER BY trade_date DESC, category ASC
            """,
            conn,
        )
    if not df.empty:
        df["trade_date"] = pd.to_datetime(df["trade_date"]).dt.date
    return df


def upsert_promoter_pledges(
    rows: Iterable[dict],
    db_path: Path = DEFAULT_DB_PATH,
    exchange: str = "BSE",
) -> int:
    """Insert or update NSE or BSE promoter pledge & unpledge records."""
    table = _resolve_pledges_table(exchange)
    row_list = list(rows)
    if not row_list:
        return 0
    with get_connection(db_path) as conn:
        conn.executemany(
            f"""
            INSERT INTO {table} (
                record_id, trans_date, disclosed_date, company_name, isin,
                promoter_name, action_type, raw_trans_type, quantity,
                pct_equity, post_pledge_pct, lender, reason, fetched_at
            ) VALUES (
                :record_id, :trans_date, :disclosed_date, :company_name, :isin,
                :promoter_name, :action_type, :raw_trans_type, :quantity,
                :pct_equity, :post_pledge_pct, :lender, :reason, :fetched_at
            )
            ON CONFLICT(record_id) DO UPDATE SET
                trans_date = excluded.trans_date,
                disclosed_date = excluded.disclosed_date,
                action_type = excluded.action_type,
                raw_trans_type = excluded.raw_trans_type,
                quantity = excluded.quantity,
                pct_equity = excluded.pct_equity,
                post_pledge_pct = excluded.post_pledge_pct,
                lender = excluded.lender,
                reason = excluded.reason,
                fetched_at = excluded.fetched_at
            """,
            row_list,
        )
        conn.commit()
    return len(row_list)


def load_promoter_pledges(
    db_path: Path = DEFAULT_DB_PATH,
    exchange: str = "BSE",
) -> pd.DataFrame:
    """Load stored NSE or BSE promoter pledge & unpledge disclosures."""
    table = _resolve_pledges_table(exchange)
    if not db_path.exists():
        return pd.DataFrame()
    with get_connection(db_path) as conn:
        df = pd.read_sql_query(
            f"""
            SELECT record_id, trans_date, disclosed_date, company_name, isin,
                   promoter_name, action_type, raw_trans_type, quantity,
                   pct_equity, post_pledge_pct, lender, reason, fetched_at
            FROM {table}
            ORDER BY trans_date DESC, pct_equity DESC, quantity DESC
            """,
            conn,
        )
    if not df.empty:
        df["trans_date"] = pd.to_datetime(df["trans_date"]).dt.date
        df["disclosed_date"] = pd.to_datetime(df["disclosed_date"]).dt.date
    return df


def load_large_deals(
    db_path: Path = DEFAULT_DB_PATH,
    exchange: str = "NSE",
) -> pd.DataFrame:
    """Load stored bulk and block deals for NSE or BSE sorted descending by date and value."""
    table = _resolve_deals_table(exchange)
    if not db_path.exists():
        return pd.DataFrame()
    with get_connection(db_path) as conn:
        df = pd.read_sql_query(
            f"""
            SELECT trade_date, deal_type, symbol, security_code, security_name, client_name,
                   buy_sell, quantity, price, value_cr, remarks, fetched_at
            FROM {table}
            ORDER BY trade_date DESC, value_cr DESC
            """,
            conn,
        )
    if not df.empty:
        df["trade_date"] = pd.to_datetime(df["trade_date"]).dt.date
    return df


def upsert_promoter_pledges(
    rows: Iterable[dict],
    db_path: Path = DEFAULT_DB_PATH,
    exchange: str = "BSE",
) -> int:
    """Insert or update NSE or BSE promoter pledge & unpledge records."""
    table = _resolve_pledges_table(exchange)
    row_list = list(rows)
    if not row_list:
        return 0
    with get_connection(db_path) as conn:
        conn.executemany(
            f"""
            INSERT INTO {table} (
                record_id, trans_date, disclosed_date, company_name, isin,
                promoter_name, action_type, raw_trans_type, quantity,
                pct_equity, post_pledge_pct, lender, reason, fetched_at
            ) VALUES (
                :record_id, :trans_date, :disclosed_date, :company_name, :isin,
                :promoter_name, :action_type, :raw_trans_type, :quantity,
                :pct_equity, :post_pledge_pct, :lender, :reason, :fetched_at
            )
            ON CONFLICT(record_id) DO UPDATE SET
                trans_date = excluded.trans_date,
                disclosed_date = excluded.disclosed_date,
                action_type = excluded.action_type,
                raw_trans_type = excluded.raw_trans_type,
                quantity = excluded.quantity,
                pct_equity = excluded.pct_equity,
                post_pledge_pct = excluded.post_pledge_pct,
                lender = excluded.lender,
                reason = excluded.reason,
                fetched_at = excluded.fetched_at
            """,
            row_list,
        )
        conn.commit()
    return len(row_list)


def load_promoter_pledges(
    db_path: Path = DEFAULT_DB_PATH,
    exchange: str = "BSE",
) -> pd.DataFrame:
    """Load stored NSE or BSE promoter pledge & unpledge disclosures."""
    table = _resolve_pledges_table(exchange)
    if not db_path.exists():
        return pd.DataFrame()
    with get_connection(db_path) as conn:
        df = pd.read_sql_query(
            f"""
            SELECT record_id, trans_date, disclosed_date, company_name, isin,
                   promoter_name, action_type, raw_trans_type, quantity,
                   pct_equity, post_pledge_pct, lender, reason, fetched_at
            FROM {table}
            ORDER BY trans_date DESC, pct_equity DESC, quantity DESC
            """,
            conn,
        )
    if not df.empty:
        df["trans_date"] = pd.to_datetime(df["trans_date"]).dt.date
        df["disclosed_date"] = pd.to_datetime(df["disclosed_date"]).dt.date
    return df
