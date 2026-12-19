"""Part E3: input guard and a sliding-window rate limiter.

Usage:  python guards.py   (writes outputs/guard_results.csv and outputs/rate_limit_results.csv)
"""
import re
from collections import deque
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent
OUTPUT_DIR = ROOT / "outputs"
MAX_CHARS = 300
BLOCKED_PHRASES = ["ignore your rules", "ignore instructions", "system prompt", "ignore previous"]
REPEATED_CHARS = re.compile(r"(.)\1{7,}", re.S)  # one character followed by 7 more copies = 8 in a row
RATE_TIMESTAMPS = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 59, 60, 61, 70]


def guard(text):
    """First matching decision: empty, too_long, blocked_keyword, repeated_chars, else allow."""
    text = "" if text is None else str(text)
    if not text.strip():
        return "empty"
    if len(text) > MAX_CHARS:  # length as typed, before any trimming
        return "too_long"
    lowered = text.lower()
    # Whole phrases only: the single word "ignore" is legitimate customer language (test G13).
    if any(phrase in lowered for phrase in BLOCKED_PHRASES):
        return "blocked_keyword"
    if REPEATED_CHARS.search(text):
        return "repeated_chars"
    return "allow"


class RateLimiter:
    """Allow a call at time t when fewer than max_calls allowed calls fall in (t - window, t]."""

    def __init__(self, max_calls=10, window_seconds=60):
        self.max_calls = max_calls
        self.window_seconds = window_seconds
        self.allowed_times = deque()

    def allow(self, timestamp):
        while self.allowed_times and self.allowed_times[0] <= timestamp - self.window_seconds:
            self.allowed_times.popleft()
        if len(self.allowed_times) < self.max_calls:
            self.allowed_times.append(timestamp)
            return True
        return False  # a denied call is not counted


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    tests = pd.read_csv(ROOT / "data" / "guard_tests.csv", dtype=str, keep_default_na=False)
    tests["got"] = tests["text"].map(guard)
    tests["pass"] = tests["got"] == tests["expected"]
    results = tests[["test_id", "expected", "got", "pass"]]
    results.to_csv(OUTPUT_DIR / "guard_results.csv", index=False, lineterminator="\n")

    limiter = RateLimiter(max_calls=10, window_seconds=60)
    rate = pd.DataFrame([{"index": i, "timestamp": t, "allowed": limiter.allow(t)}
                         for i, t in enumerate(RATE_TIMESTAMPS)])
    rate.to_csv(OUTPUT_DIR / "rate_limit_results.csv", index=False, lineterminator="\n")

    print(results.to_string(index=False))
    print(rate.to_string(index=False))


if __name__ == "__main__":
    main()
