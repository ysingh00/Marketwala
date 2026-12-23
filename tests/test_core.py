"""Unit tests for NSE & BSE parsing, investor classification, SQLite storage, and UI."""

from __future__ import annotations

from pathlib import Path

from analytics import (
    BIAS_BEARISH,
    BIAS_BULLISH,
    BIAS_CHURN,
    BIAS_MIXED_INST_BUY,
    GROUP_DII,
    GROUP_FII,
    GROUP_OTHER,
    classify_flow_bias,
    classify_investor,
    summarize_top_stocks,
)
from bse_client import (
    _extract_bse_deal_rows,
    _extract_bse_json_rows,
    _extract_bse_pledge_rows,
    generate_bse_demo_data,
    generate_pledge_demo_data,
    normalize_pledge_action,
    parse_bse_deals_csv,
)
from nse_client import (
    _extract_nse_pledge_rows,
    generate_demo_data,
    generate_nse_pledge_demo_data,
    normalize_nse_pledge_action,
    parse_nse_deals_csv,
)
from quotes import attach_quotes_columns, build_demo_quotes, direction_symbol
from storage import (
    load_fii_dii_flows,
    load_large_deals,
    load_promoter_pledges,
    upsert_fii_dii_flows,
    upsert_large_deals,
    upsert_promoter_pledges,
)


def test_investor_classification() -> None:
    assert classify_investor("MORGAN STANLEY ASIA SINGAPORE PTE") == GROUP_FII
    assert classify_investor("HDFC MUTUAL FUND") == GROUP_DII
    assert classify_investor("GRAVITON RESEARCH CAPITAL LLP") == GROUP_OTHER


def test_flow_bias_classification() -> None:
    assert classify_flow_bias(236.0, 236.0, 236.0, 0.0) == (BIAS_BULLISH, 100.0)
    assert classify_flow_bias(100.0, -80.0, -80.0, 0.0) == (BIAS_BEARISH, -80.0)
    assert classify_flow_bias(500.0, -5.0, 0.0, 0.0) == (BIAS_CHURN, -1.0)
    assert classify_flow_bias(5000.0, -250.0, 0.0, 2500.0) == (BIAS_MIXED_INST_BUY, -5.0)


def test_csv_parser_and_sqlite_roundtrip(tmp_path: Path) -> None:
    csv_bytes = (
        b"Date,Symbol,Security Name,Client Name,Buy/Sell,Quantity Traded,Trade Price / Wght. Avg. Price\n"
        b"16-Dec-2026,HDFCBANK,HDFC Bank Ltd,SBI MUTUAL FUND,BUY,1000000,1750.00\n"
        b"16-Dec-2026,HDFCBANK,HDFC Bank Ltd,GOLDMAN SACHS SINGAPORE PTE,SELL,500000,1748.00\n"
    )
    rows = parse_nse_deals_csv(csv_bytes, deal_type="BULK")
    assert len(rows) == 2
    assert rows[0]["symbol"] == "HDFCBANK"
    assert rows[0]["value_cr"] == 175.0

    db_path = tmp_path / "test.db"
    assert upsert_large_deals(rows, db_path=db_path, exchange="NSE") == 2
    loaded = load_large_deals(db_path=db_path, exchange="NSE")
    assert len(loaded) == 2

    top_stocks = summarize_top_stocks(loaded)
    assert top_stocks.iloc[0]["symbol"] == "HDFCBANK"
    assert top_stocks.iloc[0]["net_value_cr"] == round(175.0 - 87.4, 2)


def test_bse_csv_html_and_sqlite_roundtrip(tmp_path: Path) -> None:
    bse_csv = (
        b"Deal Date,Security Code,Security Name,Client Name,Deal Type,Quantity,Price\n"
        b"16/12/2026,500325,RELIANCE,GOLDMAN SACHS SINGAPORE PTE,B,1000000,1285.00\n"
        b"16/12/2026,500180,HDFCBANK,SBI MUTUAL FUND,S,500000,1740.00\n"
    )
    rows = parse_bse_deals_csv(bse_csv, deal_type="BULK")
    assert len(rows) == 2
    assert rows[0]["security_code"] == "500325"
    assert rows[0]["buy_sell"] == "BUY"
    assert rows[1]["buy_sell"] == "SELL"

    db_path = tmp_path / "bse.db"
    assert upsert_large_deals(rows, db_path=db_path, exchange="BSE") == 2
    loaded_bse = load_large_deals(db_path=db_path, exchange="BSE")
    assert len(loaded_bse) == 2
    assert load_large_deals(db_path=db_path, exchange="NSE").empty

    html = """
    <table>
      <tr><th>Deal Date</th><th>Security Code</th><th>Security Name</th><th>Client Name</th><th>Deal Type</th><th>Quantity</th><th>Price</th></tr>
      <tr><td>16-Dec-2026</td><td>532540</td><td>TCS</td><td>HDFC MUTUAL FUND</td><td>B</td><td>100000</td><td>4180.00</td></tr>
    </table>
    """
    parsed_html = _extract_bse_deal_rows(html, deal_type="BLOCK")
    assert len(parsed_html) == 1
    assert parsed_html[0]["symbol"] == "TCS"
    assert parsed_html[0]["deal_type"] == "BLOCK"

    json_payload = {
        "Table": [
            {
                "DEAL_DATE": "16/12/2026",
                "SCRIP_CODE": 506390,
                "ScripName": "SUDARCOLOR",
                "CLIENT_NAME": "SUDARSHAN SWITZERLAND HLD1 AG",
                "TRANSACTION_TYPE": "S",
                "QUANTITY": 1927000.0,
                "PRICE": 363.05,
            }
        ]
    }
    parsed_json = _extract_bse_json_rows(json_payload, deal_type="BLOCK")
    assert len(parsed_json) == 1
    assert parsed_json[0]["security_code"] == "506390"
    assert parsed_json[0]["symbol"] == "SUDARCOLOR"
    assert parsed_json[0]["buy_sell"] == "SELL"


def test_demo_data_and_flows_roundtrip(tmp_path: Path) -> None:
    flows_df, deals_df = generate_demo_data()
    bse_deals_df = generate_bse_demo_data()
    assert not flows_df.empty
    assert not deals_df.empty
    assert not bse_deals_df.empty

    db_path = tmp_path / "flows.db"
    records = flows_df.assign(trade_date=flows_df["trade_date"].astype(str)).to_dict("records")
    written = upsert_fii_dii_flows(records, db_path=db_path)
    assert written == len(records)
    loaded = load_fii_dii_flows(db_path=db_path)
    assert len(loaded) == len(records)


def test_bse_pledge_parser_and_sqlite_roundtrip(tmp_path: Path) -> None:
    from datetime import date

    assert normalize_pledge_action("Pledge Creation") == "Pledge"
    assert normalize_pledge_action("Margin pledge release") == "Unpledge"
    assert normalize_pledge_action("Pledge Invocation") == "Invocation"

    payload = {
        "Table": [
            {
                "RTAReg31_Id": 9001,
                "Com_Name": "MARKOLINES PAVEMENT TECHNOLOGIES LIMITED EQ",
                "Pro_ISIN": "INE0FW001016",
                "Prom_Name": "SANJAY BHANUDAS PATIL",
                "Trans_Type": "Pledge Creation",
                "DATE_Trans": "2026-12-16T00:00:00",
                "created_date": "2026-12-17T13:20:31",
                "QTY_Trans": 700000,
                "Per_EncShare": 3.15,
                "Per_PostPledge": 5.45,
                "name_entity_favor_shares_encumbered": "LENDER A",
                "reason_for_encumbrance": None,
            },
            {
                "RTAReg31_Id": 9002,
                "Com_Name": "SOLARA ACTIVE PHARMA SCIENCES LIMITED EQ",
                "Pro_ISIN": "INE624Z01016",
                "Prom_Name": "PRONOMZ VENTURES LLP",
                "Trans_Type": "Pledge Release",
                "DATE_Trans": "2026-12-16T00:00:00",
                "created_date": "2026-12-17T13:20:31",
                "QTY_Trans": 300000,
                "Per_EncShare": 0.62,
                "Per_PostPledge": 3.93,
                "name_entity_favor_shares_encumbered": None,
                "reason_for_encumbrance": None,
            },
        ]
    }
    rows = _extract_bse_pledge_rows(
        payload, lookback_days=30, reference_date=date(2026, 12, 17)
    )
    assert len(rows) == 2
    assert rows[0]["action_type"] == "Pledge"
    assert rows[1]["action_type"] == "Unpledge"

    db_path = tmp_path / "pledges.db"
    assert upsert_promoter_pledges(rows, db_path=db_path, exchange="BSE") == 2
    loaded = load_promoter_pledges(db_path=db_path, exchange="BSE")
    assert len(loaded) == 2
    assert load_promoter_pledges(db_path=db_path, exchange="NSE").empty
    assert not generate_pledge_demo_data().empty


def test_nse_pledge_parser_and_sqlite_isolation(tmp_path: Path) -> None:
    assert normalize_nse_pledge_action("Creation") == "Pledge"
    assert normalize_nse_pledge_action("Release") == "Unpledge"
    assert normalize_nse_pledge_action("Invocation") == "Invocation"

    payload = {
        "data": [
            {
                "seqId": "43808",
                "symbol": "MOSCHIP",
                "companyName": "Moschip Technologies Limited",
                "promoterName": "Mayuka Holdings Pvt Ltd",
                "eventDetailsType": "Creation",
                "eventDetailsTypeEncumb": "Pledge",
                "eventDetailsFromDate": "12-Oct-2026",
                "eventDetailsToDate": "12-Oct-2026",
                "broadcastdate": "08-Dec-2026 11:11:35",
                "eventDetailsHolding": "25780011",
                "eventDetailsPerc": "13.21",
                "postEventHoldingPerc": "13.21",
                "eventDetailsEntity": "Infina Finance Private Ltd",
            },
            {
                "seqId": "43809",
                "symbol": "RAMCOCEM",
                "companyName": "The Ramco Cements Limited",
                "promoterName": "M/s. Rajapalayam Mills Limited",
                "eventDetailsType": "Release",
                "eventDetailsTypeEncumb": "Pledge",
                "eventDetailsFromDate": "10-Nov-2026",
                "eventDetailsToDate": "10-Nov-2026",
                "broadcastdate": "08-Dec-2026 11:06:41",
                "eventDetailsHolding": "1500000",
                "eventDetailsPerc": "0.63",
                "postEventHoldingPerc": "18.40",
                "eventDetailsEntity": "Axis Trustee",
            },
        ]
    }
    from datetime import date

    assert len(_extract_nse_pledge_rows(payload, lookback_days=7, reference_date=date(2026, 12, 18))) == 0
    rows = _extract_nse_pledge_rows(payload, lookback_days=-1)
    assert len(rows) == 2
    assert rows[0]["action_type"] == "Pledge"
    assert rows[1]["action_type"] == "Unpledge"

    db_path = tmp_path / "nse_pledges.db"
    assert upsert_promoter_pledges(rows, db_path=db_path, exchange="NSE") == 2
    loaded_nse = load_promoter_pledges(db_path=db_path, exchange="NSE")
    assert len(loaded_nse) == 2
    assert load_promoter_pledges(db_path=db_path, exchange="BSE").empty
    assert not generate_nse_pledge_demo_data().empty


def test_quote_direction_symbols_and_attachment() -> None:
    import pandas as pd

    assert direction_symbol(12.5) == "▲"
    assert direction_symbol(-3.1) == "▼"
    assert direction_symbol(0.0) == "•"
    assert direction_symbol(None) == "—"

    df = pd.DataFrame({"symbol": ["APLAPOLLO", "UNKNOWN"]})
    quotes = {"APLAPOLLO": {"ltp": 1670.0, "change": 80.3, "pct_change": 5.05, "move": "▲"}}
    enriched = attach_quotes_columns(df, "symbol", quotes)
    assert enriched.loc[0, "ltp"] == 1670.0
    assert enriched.loc[0, "pct_change"] == 5.05
    assert enriched.loc[0, "move"] == "▲"
    assert pd.isna(enriched.loc[1, "ltp"])
    assert pd.isna(enriched.loc[1, "pct_change"])
    assert enriched.loc[1, "move"] == "—"
    demo_q = build_demo_quotes(["APLAPOLLO"])["APLAPOLLO"]
    assert demo_q["move"] != "" and "pct_change" in demo_q


def test_streamlit_app_renders_nse_and_bse_demo_mode(monkeypatch, tmp_path: Path) -> None:
    from streamlit.testing.v1 import AppTest
    import storage

    app_path = Path(__file__).resolve().parent.parent / "app.py"
    test_db = tmp_path / "app_test.db"
    monkeypatch.setattr(storage, "DEFAULT_DB_PATH", test_db)

    # Seed market snapshot + one test login in isolated test DB
    flows_df, deals_df = generate_demo_data()
    upsert_fii_dii_flows(flows_df.to_dict(orient="records"), db_path=test_db)
    upsert_large_deals(deals_df.to_dict(orient="records"), db_path=test_db, exchange="NSE")
    upsert_promoter_pledges(generate_nse_pledge_demo_data().to_dict(orient="records"), db_path=test_db, exchange="NSE")
    storage.upsert_dashboard_user("Client01", "Secret@2026", display_name="Client One", db_path=test_db)

    # Cloud mode requires login before rendering dashboard or sidebar filters
    monkeypatch.setenv("MARKETWALA_CLOUD_MODE", "1")
    at_cloud = AppTest.from_file(str(app_path), default_timeout=15)
    at_cloud.run()
    assert not at_cloud.exception
    assert not at_cloud.metric
    assert not at_cloud.tabs

    # Wrong password shows Sign-in failed error
    at_cloud.text_input(key="login_user_id").set_value("client01")
    at_cloud.text_input(key="login_password").set_value("WrongPassword")
    at_cloud.button[0].click().run()
    assert not at_cloud.exception
    assert at_cloud.error
    assert not at_cloud.metric

    # Valid credentials sign in, hide admin/local buttons, and expose Sign out + Live rates
    at_cloud.text_input(key="login_user_id").set_value("  CLIENT01  ")
    at_cloud.text_input(key="login_password").set_value("Secret@2026")
    at_cloud.button[0].click().run()
    assert not at_cloud.exception
    assert len(at_cloud.metric) == 8
    assert len(at_cloud.tabs) == 4
    cloud_main_keys = {getattr(el, "key", None) for el in at_cloud.button}
    assert "top_live_rates_btn" in cloud_main_keys
    assert "top_refresh_btn" not in cloud_main_keys
    sidebar_keys = {getattr(el, "key", None) for el in at_cloud.sidebar.button}
    assert "refresh_and_push_btn" not in sidebar_keys
    assert "push_app_changes_btn" not in sidebar_keys
    assert "cloud_logout_btn" in sidebar_keys
    assert not at_cloud.sidebar.text_input
    assert not at_cloud.sidebar.multiselect

    # Sign out returns user to login window
    at_cloud.sidebar.button(key="cloud_logout_btn").click().run()
    assert not at_cloud.exception
    assert not at_cloud.metric

    # Local hub mode opens unlocked, keeps 4 main tabs, puts Admin in sidebar, and keeps Live rates separate from Refresh data
    monkeypatch.setenv("MARKETWALA_CLOUD_MODE", "0")
    at = AppTest.from_file(str(app_path), default_timeout=15)
    at.run()
    assert not at.exception
    assert len(at.tabs) == 4
    local_top_keys = {getattr(el, "key", None) for el in at.button}
    assert {"top_live_rates_btn", "top_refresh_btn"}.issubset(local_top_keys)
    at.button(key="top_live_rates_btn").click().run()
    assert not at.exception
    assert any("live NSE & BSE share rates" in s.value for s in at.success)
    local_btn_keys = {getattr(el, "key", None) for el in at.sidebar.button}
    assert {"refresh_and_push_btn", "push_app_changes_btn", "push_users_to_cloud_btn"}.issubset(local_btn_keys)
    admin_users_tbl = at.sidebar.dataframe[0].value
    assert list(admin_users_tbl["User ID"]) == ["client01"]
    assert "password_hash" not in admin_users_tbl.columns

    # Demo mode on NSE view: 4 top KPIs + 4 pledge KPIs = 8 metrics; both date filters in sidebar
    at.sidebar.toggle(key="demo_mode_toggle").set_value(True).run()
    assert not at.exception
    assert len(at.metric) == 8
    assert "NSE" in at.metric[2].label
    nse_date_keys = {getattr(el, "key", None) for el in at.sidebar.date_input}
    assert {"nse_date_range", "nse_pledge_date_range"}.issubset(nse_date_keys)

    def _main_dfs(app_test: AppTest):
        return [df for df in app_test.dataframe if "User ID" not in df.value.columns]

    # Filter NSE Promoter pledges tab to Unpledge only
    at.get_by_key("nse_pledge_actions").set_value(["Unpledge"]).run()
    assert not at.exception
    nse_pledge_tbl = _main_dfs(at)[-1].value
    assert not nse_pledge_tbl.empty
    assert (nse_pledge_tbl["Action"] == "Unpledge").all()
    assert "Symbol" in nse_pledge_tbl.columns

    # Switch exchange to BSE via segmented_control: BSE KPI at metric[2] & BSE pledges
    at.get_by_key("selected_exchange").set_value("BSE").run()
    assert not at.exception
    assert len(at.metric) == 8
    assert "BSE" in at.metric[2].label
    bse_date_keys = {getattr(el, "key", None) for el in at.sidebar.date_input}
    assert {"bse_date_range", "bse_pledge_date_range"}.issubset(bse_date_keys)
    assert "ISIN" in _main_dfs(at)[-1].value.columns

    # Top 5 Bullish / Bearish = main[0], main[1]; stocks = main[2]; Buy-side watchlist tab = main[3]
    assert [t.label for t in at.tabs] == [
        "Most traded stocks (BSE)",
        "Buy-side watchlist (BSE)",
        "Clients & deal blotter (BSE)",
        "Promoter pledges (BSE)",
    ]
    bse_dfs = _main_dfs(at)
    assert 0 < len(bse_dfs[0].value) <= 5
    assert (bse_dfs[0].value["Net (₹ Cr)"] > 0).all()
    assert 0 < len(bse_dfs[1].value) <= 5
    assert (bse_dfs[1].value["Net (₹ Cr)"] < 0).all()

    total_bse_stocks = len(bse_dfs[2].value)
    assert "Flow bias" in bse_dfs[2].value.columns
    assert "LTP (₹)" in bse_dfs[2].value.columns
    assert "Change (%)" in bse_dfs[2].value.columns
    assert "Move" in bse_dfs[2].value.columns
    assert set(bse_dfs[2].value["Move"]).issubset({"▲", "▼", "•", "—"})

    watchlist_tbl = bse_dfs[3].value
    assert "Key Buyers / Flow Note" in watchlist_tbl.columns
    for hidden_col in ("Deal VWAP (₹)", "vs Deal (%)", "Net flow (₹ Cr)", "Inst. net (₹ Cr)", "Pledge (30d)"):
        assert hidden_col not in watchlist_tbl.columns
    assert not watchlist_tbl.empty

    assert "LTP (₹)" in bse_dfs[-1].value.columns
    assert "Change (%)" in bse_dfs[-1].value.columns
    assert "Move" in bse_dfs[-1].value.columns
    at.get_by_key("bse_stocks_tbl_bias").set_value([BIAS_BULLISH]).run()
    assert not at.exception
    bullish_df = _main_dfs(at)[2].value
    assert not bullish_df.empty
    assert (bullish_df["Flow bias"] == BIAS_BULLISH).all()

    at.get_by_key("bse_stocks_tbl_bias").set_value(list(at.get_by_key("bse_stocks_tbl_bias").options)).run()
    at.get_by_key("bse_stocks_tbl_inst").set_value("Has FII").run()
    assert not at.exception
    filtered_bse_stocks = len(_main_dfs(at)[2].value)
    assert 0 < filtered_bse_stocks < total_bse_stocks

    at.get_by_key("bse_watchlist_hide_extended").set_value(True).run()
    assert not at.exception


def test_git_push_helpers_isolate_app_and_db_changes(tmp_path: Path, monkeypatch) -> None:
    import subprocess
    import git_sync
    from git_sync import find_git_executable, push_app_changes_to_github, push_db_to_github

    git_exe = find_git_executable()
    assert git_exe is not None

    work = tmp_path / "work"
    work.mkdir()

    def _git(cwd: Path, *args: str) -> str:
        res = subprocess.run([git_exe, *args], cwd=str(cwd), capture_output=True, text=True)
        assert res.returncode == 0, f"git {' '.join(args)} failed: {res.stderr or res.stdout}"
        return res.stdout.strip()

    _git(work, "init", "-b", "main")
    _git(work, "config", "user.name", "Test User")
    _git(work, "config", "user.email", "test@example.com")

    (work / "app.py").write_text("print('v1')\n", encoding="utf-8")
    (work / "data").mkdir()
    (work / "data" / "nse_dashboard.db").write_bytes(b"db-v1")
    _git(work, "add", ".")
    _git(work, "commit", "-m", "initial")

    orig_run = subprocess.run
    remote_calls: list[tuple[str, ...]] = []

    def _fake_run(cmd, *args, **kwargs):
        git_sub = cmd[1] if len(cmd) > 1 else ""
        if git_sub in {"fetch", "pull", "push", "rev-list"}:
            remote_calls.append(tuple(cmd[1:]))
            stdout = "0" if git_sub == "rev-list" else ""
            return subprocess.CompletedProcess(cmd, 0, stdout=stdout, stderr="")
        return orig_run(cmd, *args, **kwargs)

    monkeypatch.setattr(git_sync.subprocess, "run", _fake_run)

    # Modify both app.py and data/nse_dashboard.db, then push app changes only
    (work / "app.py").write_text("print('v2')\n", encoding="utf-8")
    (work / "data" / "nse_dashboard.db").write_bytes(b"db-v2")
    ok_app, _ = push_app_changes_to_github(repo_dir=work)
    assert ok_app
    assert "data/nse_dashboard.db" in _git(work, "status", "--porcelain")
    assert "Update dashboard app" in _git(work, "log", "-1", "--pretty=%s")
    assert ("push", "origin", "main") in remote_calls
    assert not any(call[0] == "pull" for call in remote_calls)

    # Now push DB snapshot separately
    remote_calls.clear()
    ok_db, _ = push_db_to_github(repo_dir=work)
    assert ok_db
    assert _git(work, "status", "--porcelain") == ""
    assert "Refresh market snapshot" in _git(work, "log", "-1", "--pretty=%s")
    assert ("push", "origin", "main") in remote_calls


def test_fetch_data_push_db_flag(monkeypatch) -> None:
    import fetch_data

    pushed_calls: list[bool] = []
    seen_days: list[tuple[str, int]] = []
    monkeypatch.setattr(fetch_data, "push_db_to_github", lambda: (pushed_calls.append(True) or True, "Pushed ok"))
    monkeypatch.setattr(
        fetch_data,
        "prune_old_market_data",
        lambda lookback_days=7: seen_days.append(("prune", lookback_days)) or {},
    )
    monkeypatch.setattr(
        fetch_data.NseClient,
        "fetch_fii_dii_flows",
        lambda self, lookback_days=7: seen_days.append(("flows", lookback_days)) or [],
    )
    monkeypatch.setattr(
        fetch_data.NseClient,
        "fetch_large_deals",
        lambda self, lookback_days=7: seen_days.append(("nse_deals", lookback_days)) or [],
    )
    monkeypatch.setattr(
        fetch_data.NseClient,
        "fetch_promoter_pledges",
        lambda self, lookback_days=7: seen_days.append(("nse_pledges", lookback_days)) or [],
    )
    monkeypatch.setattr(
        fetch_data.BseClient,
        "fetch_large_deals",
        lambda self, lookback_days=7: seen_days.append(("bse_deals", lookback_days)) or [],
    )
    monkeypatch.setattr(
        fetch_data.BseClient,
        "fetch_promoter_pledges",
        lambda self, lookback_days=7: seen_days.append(("bse_pledges", lookback_days)) or [],
    )

    assert fetch_data.main(["--push-db"]) == 0
    assert pushed_calls == [True]
    assert dict(seen_days) == {
        "flows": 7,
        "nse_deals": 7,
        "nse_pledges": 7,
        "bse_deals": 7,
        "bse_pledges": 7,
        "prune": 7,
    }


def test_auth_hashing_and_user_crud(tmp_path: Path) -> None:
    from auth import generate_temp_password, hash_password, verify_password
    from storage import (
        authenticate_dashboard_user,
        delete_dashboard_user,
        has_active_dashboard_users,
        list_dashboard_users,
        reset_dashboard_user_password,
        set_dashboard_user_active,
        upsert_dashboard_user,
    )

    pw = generate_temp_password()
    assert len(pw) >= 8
    stored = hash_password(pw)
    assert stored.startswith("pbkdf2_sha256$")
    assert pw not in stored
    assert verify_password(pw, stored)
    assert not verify_password("wrong-password", stored)

    db_path = tmp_path / "users.db"
    assert not has_active_dashboard_users(db_path)

    uid = upsert_dashboard_user("  Rahul.Sharma  ", "StrongPass#2026", display_name="Rahul", db_path=db_path)
    assert uid == "rahul.sharma"
    assert has_active_dashboard_users(db_path)

    profile = authenticate_dashboard_user("RAHUL.SHARMA", "StrongPass#2026", db_path=db_path)
    assert profile == {"user_id": "rahul.sharma", "display_name": "Rahul"}
    assert authenticate_dashboard_user("rahul.sharma", "WrongPass", db_path=db_path) is None

    users_df = list_dashboard_users(db_path)
    assert list(users_df.columns) == ["user_id", "display_name", "is_active", "created_at", "updated_at"]
    assert "password_hash" not in users_df.columns

    assert set_dashboard_user_active("rahul.sharma", False, db_path=db_path)
    assert not has_active_dashboard_users(db_path)
    assert authenticate_dashboard_user("rahul.sharma", "StrongPass#2026", db_path=db_path) is None

    assert set_dashboard_user_active("rahul.sharma", True, db_path=db_path)
    assert reset_dashboard_user_password("rahul.sharma", "NewPass#9999", db_path=db_path)
    assert authenticate_dashboard_user("rahul.sharma", "StrongPass#2026", db_path=db_path) is None
    assert authenticate_dashboard_user("rahul.sharma", "NewPass#9999", db_path=db_path) is not None

    assert delete_dashboard_user("rahul.sharma", db_path=db_path)
    assert list_dashboard_users(db_path).empty


def test_build_buy_watchlist_ranking_and_pledge_flags() -> None:
    from datetime import date
    import pandas as pd
    from analytics import build_buy_watchlist

    deals = pd.DataFrame(
        [
            {
                "trade_date": date(2026, 12, 17),
                "deal_type": "BULK",
                "symbol": "GRINFRA",
                "security_name": "G R Infraprojects Limited",
                "client_name": "ICICI PRUDENTIAL MUTUAL FUND",
                "buy_sell": "BUY",
                "quantity": 100000,
                "price": 716.50,
                "value_cr": 7.165,
            },
            {
                "trade_date": date(2026, 12, 17),
                "deal_type": "BULK",
                "symbol": "PROPBUY",
                "security_name": "Prop Capital Demo Ltd",
                "client_name": "ALPHA TRADING LLP",
                "buy_sell": "BUY",
                "quantity": 100000,
                "price": 100.00,
                "value_cr": 10.0,
            },
        ]
    )
    top = summarize_top_stocks(deals)
    top["ltp"] = [720.0, 725.0] if top.iloc[0]["symbol"] == "PROPBUY" else [725.0, 720.0]
    top["pct_change"] = [1.5, -0.5]
    top["move"] = ["▲", "▼"]

    pledges = pd.DataFrame(
        [
            {
                "trans_date": date(2026, 12, 10),
                "company_name": "G R INFRAPROJECTS LIMITED",
                "isin": "INE201P01022",
                "action_type": "Pledge",
                "pct_equity": 0.12,
            }
        ]
    )

    wl = build_buy_watchlist(deals, top, pledges_df=pledges)
    assert list(wl["symbol"]) == ["GRINFRA", "PROPBUY"]
    assert wl.loc[0, "setup"] == "Strong Bullish Flow"
    assert wl.loc[0, "deal_vwap"] == 716.5
    assert wl.loc[0, "pledge_flag"] == "Pledge 0.12% (2026-12-10)"
    assert wl.loc[1, "pledge_flag"] == "None (7d)"
    assert "ICICI PRUDENTIAL MUTUAL FUND" in wl.loc[0, "flow_note"]
    assert "Buy VWAP ₹716.50" in wl.loc[0, "flow_note"]
    assert "Pledge 0.12% (2026-12-10)" in wl.loc[0, "flow_note"]
    assert "No 7d pledge" in wl.loc[1, "flow_note"]


def test_prune_old_market_data_and_7day_lookback_filter(tmp_path: Path) -> None:
    from datetime import date, timedelta
    from parsing import filter_recent_rows
    from storage import (
        authenticate_dashboard_user,
        load_fii_dii_flows,
        load_large_deals,
        load_promoter_pledges,
        prune_old_market_data,
        upsert_dashboard_user,
    )

    ref = date(2026, 12, 18)
    old_dt = (ref - timedelta(days=10)).isoformat()
    recent_dt = (ref - timedelta(days=2)).isoformat()

    raw_rows = [{"trade_date": old_dt, "v": 1}, {"trade_date": recent_dt, "v": 2}]
    filtered = filter_recent_rows(raw_rows, date_key="trade_date", lookback_days=7, reference_date=ref)
    assert [r["trade_date"] for r in filtered] == [recent_dt]

    db_path = tmp_path / "prune.db"
    upsert_dashboard_user("admin", "StrongPass#2026", db_path=db_path)
    upsert_fii_dii_flows(
        [
            {"trade_date": old_dt, "category": "FII/FPI", "buy_value_cr": 100, "sell_value_cr": 90, "net_value_cr": 10, "fetched_at": "T"},
            {"trade_date": recent_dt, "category": "FII/FPI", "buy_value_cr": 200, "sell_value_cr": 150, "net_value_cr": 50, "fetched_at": "T"},
        ],
        db_path=db_path,
    )
    for ex in ("NSE", "BSE"):
        upsert_large_deals(
            [
                {"trade_date": old_dt, "deal_type": "BULK", "symbol": "OLD", "security_name": "Old Ltd", "client_name": "C1", "buy_sell": "BUY", "quantity": 100, "price": 10.0, "value_cr": 0.01, "remarks": "", "fetched_at": "T"},
                {"trade_date": recent_dt, "deal_type": "BULK", "symbol": "NEW", "security_name": "New Ltd", "client_name": "C2", "buy_sell": "BUY", "quantity": 100, "price": 10.0, "value_cr": 0.01, "remarks": "", "fetched_at": "T"},
            ],
            db_path=db_path,
            exchange=ex,
        )
        upsert_promoter_pledges(
            [
                {"record_id": f"{ex}-OLD", "trans_date": old_dt, "disclosed_date": old_dt, "company_name": "Old Ltd", "isin": "INE1", "promoter_name": "P1", "action_type": "Pledge", "raw_trans_type": "Pledge", "quantity": 10, "pct_equity": 1.0, "post_pledge_pct": 1.0, "lender": "", "reason": "", "fetched_at": "T"},
                {"record_id": f"{ex}-NEW", "trans_date": recent_dt, "disclosed_date": recent_dt, "company_name": "New Ltd", "isin": "INE2", "promoter_name": "P2", "action_type": "Pledge", "raw_trans_type": "Pledge", "quantity": 10, "pct_equity": 1.0, "post_pledge_pct": 1.0, "lender": "", "reason": "", "fetched_at": "T"},
            ],
            db_path=db_path,
            exchange=ex,
        )

    deleted = prune_old_market_data(lookback_days=7, reference_date=ref, db_path=db_path)
    assert all(count == 1 for count in deleted.values())
    assert list(load_fii_dii_flows(db_path=db_path)["trade_date"].astype(str)) == [recent_dt]
    assert list(load_large_deals(db_path=db_path, exchange="NSE")["symbol"]) == ["NEW"]
    assert list(load_large_deals(db_path=db_path, exchange="BSE")["symbol"]) == ["NEW"]
    assert list(load_promoter_pledges(db_path=db_path, exchange="NSE")["isin"]) == ["INE2"]
    assert list(load_promoter_pledges(db_path=db_path, exchange="BSE")["isin"]) == ["INE2"]
    # User accounts must survive market pruning
    assert authenticate_dashboard_user("admin", "StrongPass#2026", db_path=db_path) is not None
