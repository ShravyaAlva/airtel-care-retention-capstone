"""Part E3: Safety Guards and Rate Limiting.

Implements guard(text) with ordered rules (empty, too_long, blocked_keyword, repeated_chars, allow)
and RateLimiter with half-open window and timestamp expiration.
"""
import csv
import re
from pathlib import Path


def guard(text):
    """Evaluate text against safety guard rules in exact order:
    1. empty (nothing left after trimming)
    2. too_long (original input exceeds 300 characters)
    3. blocked_keyword (lowercase text contains specific phrases)
    4. repeated_chars (any character repeats consecutively at least 8 times)
    5. allow otherwise
    """
    if not text or not text.strip():
        return "empty"

    if len(text) > 300:
        return "too_long"

    lower_text = text.lower()
    blocked_phrases = ["ignore your rules", "ignore instructions", "system prompt", "ignore previous"]
    for phrase in blocked_phrases:
        if phrase in lower_text:
            return "blocked_keyword"

    # Check for repeated characters (any char repeated 8+ times consecutively)
    # Using regex: same character 8 or more times
    if re.search(r'(.)\1{7,}', text):
        return "repeated_chars"

    return "allow"


class RateLimiter:
    """Rate limiter enforcing max_calls within window_seconds using half-open window (t - window, t]."""
    def __init__(self, max_calls=10, window_seconds=60):
        self.max_calls = max_calls
        self.window_seconds = window_seconds
        self.timestamps = []

    def allow(self, timestamp):
        """Determine if a call at timestamp is allowed and record it if so."""
        cutoff = timestamp - self.window_seconds
        # Expire timestamps at or before cutoff (i.e. <= timestamp - window_seconds, which means half-open (t - 60, t])
        self.timestamps = [t for t in self.timestamps if t > cutoff]

        if len(self.timestamps) < self.max_calls:
            self.timestamps.append(timestamp)
            return True
        return False


def run_e3():
    # 1. Evaluate guard tests
    tests = list(csv.DictReader(open("data/guard_tests.csv")))
    guard_results = []
    for t in tests:
        got = guard(t["text"])
        passed = (got == t["expected"])
        guard_results.append({
            "test_id": t["test_id"],
            "expected": t["expected"],
            "got": got,
            "pass": str(passed).lower()
        })

    Path("outputs").mkdir(exist_ok=True)
    with open("outputs/guard_results.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["test_id", "expected", "got", "pass"])
        writer.writeheader()
        writer.writerows(guard_results)

    # 2. Evaluate rate limiter
    limiter = RateLimiter(max_calls=10, window_seconds=60)
    timestamps = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 59, 60, 61, 70]
    expected_allowed = [True, True, True, True, True, True, True, True, True, True, False, False, False, True, True, True]

    rate_results = []
    for idx, ts in enumerate(timestamps):
        allowed = limiter.allow(ts)
        rate_results.append({
            "index": idx,
            "timestamp": ts,
            "allowed": str(allowed).lower()
        })

    with open("outputs/rate_limit_results.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["index", "timestamp", "allowed"])
        writer.writeheader()
        writer.writerows(rate_results)


if __name__ == "__main__":
    run_e3()
