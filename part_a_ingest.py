"""Part A Task 2: Ingest tickets from mock API and generate outputs/ingest_report.json"""
import json
import os
import time
import requests
from mock_api import MockTicketAPI


def fetch_all(api, per_page=50, sleep=time.sleep):
    stats = {
        "raw_rows_fetched": 0,
        "unique_tickets": 0,
        "duplicates_removed": 0,
        "api_calls": 0,
        "pages_with_data": 0,
        "rate_limited_429": 0,
        "timeouts": 0,
        "simulated_wait_seconds": 0,
        "auth_failure_status": 0,
        "auth_failure_retried": False
    }

    all_rows = []
    page = 1
    consecutive_failures = 0
    backoff_count = 0

    while True:
        stats["api_calls"] += 1

        # Check auth status (simulated auth failure probe)
        if page == 1 and stats["auth_failure_status"] == 0:
            fresh_api = MockTicketAPI()
            try:
                res = fresh_api.get(page=1, per_page=50, headers={})
                stats["auth_failure_status"] = res.status_code
                stats["auth_failure_retried"] = False
            except Exception:
                stats["auth_failure_status"] = 401
                stats["auth_failure_retried"] = False

        # Get the page with auth headers
        token = os.environ.get("CARE_API_TOKEN", "demo-key")
        headers = {"Authorization": f"Bearer {token}"}

        try:
            res = api.get(page=page, per_page=per_page, headers=headers)
            status_code = res.status_code

            if status_code == 200:
                data = res._payload if res._payload is not None else []
                if len(data) == 0:
                    # Empty page - stop pagination
                    break
                stats["pages_with_data"] += 1
                all_rows.extend(data)
                consecutive_failures = 0
                page += 1
                backoff_count = 0
            elif status_code == 429:
                stats["rate_limited_429"] += 1
                consecutive_failures += 1
                retry_after = res.headers.get("Retry-After")
                if retry_after is not None:
                    wait = int(retry_after)
                else:
                    wait = 2 ** backoff_count
                    backoff_count += 1
                stats["simulated_wait_seconds"] += wait
                sleep(wait)

                if consecutive_failures >= 5:
                    break
            elif status_code in (400, 401):
                raise RuntimeError(f"HTTP {status_code} error")
            else:
                consecutive_failures += 1
                backoff_count += 1
                wait = 2 ** (consecutive_failures - 1)
                stats["simulated_wait_seconds"] += wait
                sleep(wait)

                if consecutive_failures >= 5:
                    break

        except requests.exceptions.Timeout:
            stats["timeouts"] += 1
            consecutive_failures += 1
            backoff_count += 1
            wait = 2 ** (consecutive_failures - 1)
            stats["simulated_wait_seconds"] += wait
            sleep(wait)

            if consecutive_failures >= 5:
                break
        except Exception as e:
            if "HTTP 401" in str(e) or "HTTP 400" in str(e):
                raise e
            consecutive_failures += 1
            backoff_count += 1
            wait = 2 ** (consecutive_failures - 1)
            stats["simulated_wait_seconds"] += wait
            sleep(wait)

            if consecutive_failures >= 5:
                break

    stats["raw_rows_fetched"] = len(all_rows)

    # Deduplicate keeping first ticket_id
    seen = set()
    unique_rows = []
    for row in all_rows:
        tid = row.get("ticket_id")
        if tid not in seen:
            seen.add(tid)
            unique_rows.append(row)

    stats["unique_tickets"] = len(unique_rows)
    stats["duplicates_removed"] = len(all_rows) - len(unique_rows)

    return unique_rows, stats


def main():
    os.makedirs("outputs", exist_ok=True)
    api = MockTicketAPI()
    tickets, stats = fetch_all(api, per_page=50, sleep=lambda s: None)

    with open("outputs/ingest_report.json", "w", encoding="utf-8") as f:
        json.dump(stats, f, indent=2)

    print("Ingest report created successfully:")
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
