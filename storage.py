"""SQLite persistence layer for NSE & BSE FII/DII flows and bulk/block deals."""

from __future__ import annotations

import sqlite3
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Iterable

import pandas as pd

from auth import hash_password, normalize_user_id, validate_user_id, verify_password

DEFAULT_DB_PATH = Path(__file__).resolve().parent / "data" / "nse_dashboard.db"
DEFAULT_RETENTION_DAYS = 7

_MARKET_DATE_COLUMNS = (
    ("fii_dii_flows", "trade_date"),
    ("large_deals", "trade_date"),
    ("bse_large_deals", "trade_date"),
    ("promoter_pledges", "trans_date"),
    ("nse_promoter_pledges", "trans_date"),
)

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

        CREATE TABLE IF NOT EXISTS dashboard_users (
            user_id TEXT PRIMARY KEY,
            display_name TEXT NOT NULL DEFAULT '',
            password_hash TEXT NOT NULL,
            is_active INTEGER NOT NULL DEFAULT 1,
            created_at TEXT NOT NULL,
            updated_at TEXT NOT NULL
        );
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


def upsert_fii_dii_flows(rows: Iterable[dict], db_path: Path | None = None) -> int:
    """Insert or update daily aggregate FII/DII flow rows. Returns row count written."""
    resolved = _resolve_db_path(db_path)
    row_list = list(rows)
    if not row_list:
        return 0
    with get_connection(resolved) as conn:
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
    db_path: Path | None = None,
    exchange: str = "NSE",
) -> int:
    """Insert or update daily bulk/block deal rows for NSE or BSE."""
    resolved = _resolve_db_path(db_path)
    table = _resolve_deals_table(exchange)
    row_list = [{**row, "security_code": row.get("security_code", "")} for row in rows]
    if not row_list:
        return 0
    with get_connection(resolved) as conn:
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


def load_fii_dii_flows(db_path: Path | None = None) -> pd.DataFrame:
    """Load stored FII/DII flows sorted descending by date."""
    resolved = _resolve_db_path(db_path)
    if not resolved.exists():
        return pd.DataFrame()
    with get_connection(resolved) as conn:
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
    db_path: Path | None = None,
    exchange: str = "BSE",
) -> int:
    """Insert or update NSE or BSE promoter pledge & unpledge records."""
    resolved = _resolve_db_path(db_path)
    table = _resolve_pledges_table(exchange)
    row_list = list(rows)
    if not row_list:
        return 0
    with get_connection(resolved) as conn:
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
    db_path: Path | None = None,
    exchange: str = "BSE",
) -> pd.DataFrame:
    """Load stored NSE or BSE promoter pledge & unpledge disclosures."""
    resolved = _resolve_db_path(db_path)
    table = _resolve_pledges_table(exchange)
    if not resolved.exists():
        return pd.DataFrame()
    with get_connection(resolved) as conn:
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
    db_path: Path | None = None,
    exchange: str = "NSE",
) -> pd.DataFrame:
    """Load stored bulk and block deals for NSE or BSE sorted descending by date and value."""
    resolved = _resolve_db_path(db_path)
    table = _resolve_deals_table(exchange)
    if not resolved.exists():
        return pd.DataFrame()
    with get_connection(resolved) as conn:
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


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def _resolve_db_path(db_path: Path | None) -> Path:
    return db_path if db_path is not None else DEFAULT_DB_PATH


def upsert_dashboard_user(
    user_id: str,
    password: str,
    *,
    display_name: str = "",
    is_active: bool = True,
    db_path: Path | None = None,
) -> str:
    """Create or update a dashboard user with a salted PBKDF2 password hash."""
    resolved = _resolve_db_path(db_path)
    ok, norm_or_err = validate_user_id(user_id)
    if not ok:
        raise ValueError(norm_or_err)
    pw_hash = hash_password(password)
    now_iso = _utc_now_iso()
    clean_name = display_name.strip() or norm_or_err
    with get_connection(resolved) as conn:
        conn.execute(
            """
            INSERT INTO dashboard_users (
                user_id, display_name, password_hash, is_active, created_at, updated_at
            ) VALUES (?, ?, ?, ?, ?, ?)
            ON CONFLICT(user_id) DO UPDATE SET
                display_name = excluded.display_name,
                password_hash = excluded.password_hash,
                is_active = excluded.is_active,
                updated_at = excluded.updated_at
            """,
            (norm_or_err, clean_name, pw_hash, 1 if is_active else 0, now_iso, now_iso),
        )
        conn.commit()
    return norm_or_err


def reset_dashboard_user_password(
    user_id: str,
    new_password: str,
    *,
    db_path: Path | None = None,
) -> bool:
    """Reset password hash for an existing dashboard user."""
    resolved = _resolve_db_path(db_path)
    norm_id = normalize_user_id(user_id)
    if not norm_id or not resolved.exists():
        return False
    pw_hash = hash_password(new_password)
    with get_connection(resolved) as conn:
        cur = conn.execute(
            "UPDATE dashboard_users SET password_hash = ?, updated_at = ? WHERE user_id = ?",
            (pw_hash, _utc_now_iso(), norm_id),
        )
        conn.commit()
        return cur.rowcount > 0


def set_dashboard_user_active(
    user_id: str,
    is_active: bool,
    *,
    db_path: Path | None = None,
) -> bool:
    """Enable or disable a dashboard user account without deleting it."""
    resolved = _resolve_db_path(db_path)
    norm_id = normalize_user_id(user_id)
    if not norm_id or not resolved.exists():
        return False
    with get_connection(resolved) as conn:
        cur = conn.execute(
            "UPDATE dashboard_users SET is_active = ?, updated_at = ? WHERE user_id = ?",
            (1 if is_active else 0, _utc_now_iso(), norm_id),
        )
        conn.commit()
        return cur.rowcount > 0


def delete_dashboard_user(user_id: str, *, db_path: Path | None = None) -> bool:
    """Delete a dashboard user account permanently."""
    resolved = _resolve_db_path(db_path)
    norm_id = normalize_user_id(user_id)
    if not norm_id or not resolved.exists():
        return False
    with get_connection(resolved) as conn:
        cur = conn.execute("DELETE FROM dashboard_users WHERE user_id = ?", (norm_id,))
        conn.commit()
        return cur.rowcount > 0


def authenticate_dashboard_user(
    user_id: str,
    password: str,
    *,
    db_path: Path | None = None,
) -> dict[str, str] | None:
    """Verify credentials against SQLite and return user profile dict on success."""
    resolved = _resolve_db_path(db_path)
    norm_id = normalize_user_id(user_id)
    if not norm_id or not password or not resolved.exists():
        return None
    with get_connection(resolved) as conn:
        row = conn.execute(
            """
            SELECT user_id, display_name, password_hash, is_active
            FROM dashboard_users
            WHERE user_id = ?
            """,
            (norm_id,),
        ).fetchone()
    if not row:
        return None
    uid, display_name, stored_hash, is_active = row
    if not is_active or not verify_password(password, stored_hash):
        return None
    return {"user_id": str(uid), "display_name": str(display_name or uid)}


def has_active_dashboard_users(db_path: Path | None = None) -> bool:
    """Return True if at least one active user exists in dashboard_users."""
    resolved = _resolve_db_path(db_path)
    if not resolved.exists():
        return False
    with get_connection(resolved) as conn:
        row = conn.execute(
            "SELECT 1 FROM dashboard_users WHERE is_active = 1 LIMIT 1"
        ).fetchone()
    return row is not None


def list_dashboard_users(db_path: Path | None = None) -> pd.DataFrame:
    """List dashboard users (metadata only, never returning password hashes)."""
    resolved = _resolve_db_path(db_path)
    if not resolved.exists():
        return pd.DataFrame(columns=["user_id", "display_name", "is_active", "created_at", "updated_at"])
    with get_connection(resolved) as conn:
        df = pd.read_sql_query(
            """
            SELECT user_id, display_name, is_active, created_at, updated_at
            FROM dashboard_users
            ORDER BY user_id ASC
            """,
            conn,
        )
    if not df.empty:
        df["is_active"] = df["is_active"].astype(bool)
    return df


def prune_old_market_data(
    lookback_days: int = DEFAULT_RETENTION_DAYS,
    *,
    reference_date: date | None = None,
    db_path: Path | None = None,
) -> dict[str, int]:
    """Delete market rows older than lookback_days while keeping dashboard_users intact."""
    resolved = _resolve_db_path(db_path)
    if not resolved.exists():
        return {tbl: 0 for tbl, _ in _MARKET_DATE_COLUMNS}

    cutoff_iso = ((reference_date or date.today()) - timedelta(days=lookback_days)).isoformat()
    deleted: dict[str, int] = {}
    with get_connection(resolved) as conn:
        for table_name, date_col in _MARKET_DATE_COLUMNS:
            cur = conn.execute(f"DELETE FROM {table_name} WHERE {date_col} < ?", (cutoff_iso,))
            deleted[table_name] = int(cur.rowcount or 0)
        conn.commit()
        conn.execute("PRAGMA wal_checkpoint(TRUNCATE);")
    return deleted
