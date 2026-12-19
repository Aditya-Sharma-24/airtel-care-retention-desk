"""Part A, Task 2: ingest tickets from the paginated, rate-limited ticket service.

Usage:  python part_a_ingest.py   (writes outputs/ingest_report.json)
"""
import json
import os
import time
from pathlib import Path

import requests

from mock_api import MockTicketAPI

ROOT = Path(__file__).resolve().parent
OUTPUT_DIR = ROOT / "outputs"
MAX_CONSECUTIVE_FAILURES = 5


class APIError(RuntimeError):
    """A non-retryable HTTP failure; keeps the status code for reporting."""

    def __init__(self, status_code, message):
        super().__init__(message)
        self.status_code = status_code


def auth_headers():
    # The token is read from the environment and never printed or logged.
    return {"Authorization": "Bearer " + os.environ.get("CARE_API_TOKEN", "demo-key")}


def new_stats():
    return {
        "raw_rows_fetched": 0,
        "unique_tickets": 0,
        "duplicates_removed": 0,
        "api_calls": 0,
        "pages_with_data": 0,
        "rate_limited_429": 0,
        "timeouts": 0,
        "simulated_wait_seconds": 0,
    }


def get_page(api, page, per_page, headers, sleep, stats):
    """Fetch one page, retrying 429s and timeouts; return the JSON list.

    Waits use Retry-After when present, otherwise 1, 2, 4, ... seconds (doubling per
    consecutive failure on this page). The 5th consecutive failure raises.
    400 and 401 raise immediately without a retry.
    """
    failures = 0
    while True:
        stats["api_calls"] += 1
        try:
            response = api.get(page=page, per_page=per_page, headers=headers)
        except requests.exceptions.Timeout:
            stats["timeouts"] += 1
            retry_after = None
        else:
            if response.status_code in (400, 401):
                raise APIError(response.status_code,
                               f"Ticket API returned HTTP {response.status_code} on page {page}; not retried")
            if response.status_code == 429:
                stats["rate_limited_429"] += 1
                # The stand-in returns a plain dict, so the header key must match exactly.
                retry_after = response.headers.get("Retry-After")
            elif response.ok:
                return response.json()
            else:
                raise APIError(response.status_code,
                               f"Ticket API returned unexpected HTTP {response.status_code} on page {page}")

        failures += 1
        if failures >= MAX_CONSECUTIVE_FAILURES:
            raise RuntimeError(f"{failures} consecutive failures on page {page}; giving up")
        try:
            wait = int(retry_after) if retry_after is not None else 2 ** (failures - 1)
        except ValueError:
            wait = 2 ** (failures - 1)
        sleep(wait)
        stats["simulated_wait_seconds"] += wait


def fetch_all(api, per_page=50, sleep=time.sleep, headers=None):
    """Fetch every page until the first empty one; return (unique rows, stats)."""
    headers = auth_headers() if headers is None else headers
    stats = new_stats()
    rows = []
    page = 1
    while True:
        batch = get_page(api, page, per_page, headers, sleep, stats)
        if not batch:  # the empty page still counted as a call inside get_page
            break
        stats["pages_with_data"] += 1
        stats["raw_rows_fetched"] += len(batch)
        rows.extend(batch)
        page += 1

    # Records inserted while paging are delivered twice: keep the first copy.
    seen, unique = set(), []
    for row in rows:
        if row["ticket_id"] not in seen:
            seen.add(row["ticket_id"])
            unique.append(row)
    stats["unique_tickets"] = len(unique)
    stats["duplicates_removed"] = stats["raw_rows_fetched"] - len(unique)
    return unique, stats


def check_auth_failure():
    """Call a fresh API once without the header, through fetch_all's own error handling."""
    api = MockTicketAPI(str(ROOT / "data" / "ticket_store.json"))
    try:
        fetch_all(api, sleep=lambda s: None, headers={})
    except APIError as err:
        return err.status_code, api.calls > 1
    return None, api.calls > 1


def main():
    api = MockTicketAPI(str(ROOT / "data" / "ticket_store.json"))
    rows, stats = fetch_all(api, sleep=lambda s: None)
    status, retried = check_auth_failure()
    stats["auth_failure_status"] = status
    stats["auth_failure_retried"] = retried

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    with open(OUTPUT_DIR / "ingest_report.json", "w", encoding="utf-8") as f:
        json.dump(stats, f, indent=2)
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
