"""Standalone CLI script to fetch latest NSE & BSE institutional data and promoter pledges."""

from __future__ import annotations

import argparse
import sys

from bse_client import BseClient, BseFetchError
from git_sync import push_db_to_github
from nse_client import NseClient, NseFetchError
from parsing import DEFAULT_LOOKBACK_DAYS
from storage import (
    prune_old_market_data,
    upsert_fii_dii_flows,
    upsert_large_deals,
    upsert_promoter_pledges,
)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Fetch latest NSE and BSE institutional deals & promoter pledge disclosures."
    )
    parser.add_argument(
        "--exchange",
        choices=("all", "nse", "bse", "pledges"),
        default="all",
        help="Which feed to fetch (default: all).",
    )
    parser.add_argument(
        "--days",
        "--pledge-days",
        dest="lookback_days",
        type=int,
        default=DEFAULT_LOOKBACK_DAYS,
        help="Rolling lookback window in days from today for fetching & retention (default: 7).",
    )
    parser.add_argument(
        "--push-db",
        action="store_true",
        help="Commit and push data/nse_dashboard.db to GitHub after fetching.",
    )
    args = parser.parse_args(argv)
    lookback = max(0, int(args.lookback_days))
    exit_code = 0

    if args.exchange in ("all", "nse"):
        nse = NseClient()
        try:
            flows = nse.fetch_fii_dii_flows(lookback_days=lookback)
            print(f"Saved {upsert_fii_dii_flows(flows)} NSE FII/DII flow rows.")
        except NseFetchError as exc:
            print(f"[ERROR] NSE FII/DII fetch failed: {exc}", file=sys.stderr)
            exit_code = 1

        try:
            deals = nse.fetch_large_deals(lookback_days=lookback)
            print(f"Saved {upsert_large_deals(deals, exchange='NSE')} NSE bulk/block deal rows.")
        except NseFetchError as exc:
            print(f"[ERROR] NSE large deals fetch failed: {exc}", file=sys.stderr)
            exit_code = 1

    if args.exchange in ("all", "bse"):
        bse = BseClient()
        try:
            bse_deals = bse.fetch_large_deals(lookback_days=lookback)
            print(f"Saved {upsert_large_deals(bse_deals, exchange='BSE')} BSE bulk/block deal rows.")
        except BseFetchError as exc:
            print(f"[ERROR] BSE large deals fetch failed: {exc}", file=sys.stderr)
            exit_code = 1

    if args.exchange in ("all", "pledges", "bse"):
        bse = BseClient()
        try:
            pledge_rows = bse.fetch_promoter_pledges(lookback_days=lookback)
            print(
                f"Saved {upsert_promoter_pledges(pledge_rows, exchange='BSE')} BSE promoter pledge/unpledge rows "
                f"(last {lookback} days)."
            )
        except BseFetchError as exc:
            print(f"[ERROR] BSE promoter pledges fetch failed: {exc}", file=sys.stderr)
            exit_code = 1

    if args.exchange in ("all", "pledges", "nse"):
        nse = NseClient()
        try:
            nse_pledges = nse.fetch_promoter_pledges(lookback_days=lookback)
            print(
                f"Saved {upsert_promoter_pledges(nse_pledges, exchange='NSE')} NSE promoter pledge/unpledge rows "
                f"(last {lookback} days)."
            )
        except NseFetchError as exc:
            print(f"[ERROR] NSE promoter pledges fetch failed: {exc}", file=sys.stderr)
            exit_code = 1

    pruned = prune_old_market_data(lookback_days=lookback)
    total_pruned = sum(pruned.values())
    print(f"Removed {total_pruned} old rows older than {lookback} days.")

    if args.push_db:
        push_ok, push_msg = push_db_to_github()
        print(f"Cloud push: {push_msg}")
        if not push_ok:
            print(f"[ERROR] Cloud push failed: {push_msg}", file=sys.stderr)
            exit_code = 1

    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())
