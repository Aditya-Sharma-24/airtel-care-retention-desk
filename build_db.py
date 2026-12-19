"""Part B, Tasks 1-2: build data/care.db from the clean files and prove the constraints work.

Usage:  python build_db.py   (writes outputs/db_counts.csv and outputs/constraint_tests.csv)
"""
import sqlite3
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
CLEAN_DIR = DATA_DIR / "clean"
OUTPUT_DIR = ROOT / "outputs"
DB_PATH = DATA_DIR / "care.db"
TABLES = ["plans", "subscribers", "agents", "tickets", "monthly_usage"]

SUBSCRIBER_DB_COLUMNS = ["subscriber_id", "name", "phone", "city", "plan_id", "contract", "tenure_months",
                         "monthly_charges_inr", "support_calls_30d", "autopay", "signup_date",
                         "cancellation_reason", "retention_offer_declined", "churned"]


def connect(path=DB_PATH):
    """Every connection enforces foreign keys."""
    con = sqlite3.connect(path)
    con.execute("PRAGMA foreign_keys = ON")
    return con


def load_frames():
    plans = pd.read_csv(DATA_DIR / "plans.csv")
    agents = pd.read_csv(DATA_DIR / "agents.csv")
    subscribers = pd.read_csv(CLEAN_DIR / "subscribers.csv", dtype={"phone": str})
    # Bookkeeping columns (*_imputed, billing_mismatch, signup_date_invalid) stay out of the database.
    subscribers = subscribers[SUBSCRIBER_DB_COLUMNS].copy()
    subscribers["autopay"] = subscribers["autopay"].map({"Yes": 1, "No": 0}).astype(int)
    tickets = pd.read_csv(CLEAN_DIR / "tickets.csv")
    usage = pd.read_csv(CLEAN_DIR / "monthly_usage.csv")
    return {"plans": plans, "subscribers": subscribers, "agents": agents, "tickets": tickets,
            "monthly_usage": usage}


def build(con):
    con.executescript((ROOT / "schema.sql").read_text(encoding="utf-8"))
    # Parents before children so every foreign key resolves during the load.
    for table, frame in load_frames().items():
        frame = frame.astype(object).where(frame.notna(), None)  # NaN -> NULL
        placeholders = ", ".join("?" for _ in frame.columns)
        con.executemany(f"INSERT INTO {table} ({', '.join(frame.columns)}) VALUES ({placeholders})",
                        frame.itertuples(index=False, name=None))
    con.commit()


def table_counts(con):
    return pd.DataFrame([{"table": t, "rows": con.execute(f"SELECT COUNT(*) FROM {t}").fetchone()[0]}
                         for t in TABLES])


def subscriber_insert(omit=(), **overrides):
    """An INSERT for one test subscriber; columns in `omit` are left to their defaults."""
    row = {"subscriber_id": "S9990", "name": "Test Person", "phone": "9000000001", "city": "Delhi",
           "plan_id": "P01", "contract": "month-to-month", "tenure_months": 12, "monthly_charges_inr": 299.0,
           "support_calls_30d": 0, "autopay": 1, "signup_date": "2025-10-31", "cancellation_reason": None,
           "retention_offer_declined": 0, "churned": 0}
    row.update(overrides)
    row = {k: v for k, v in row.items() if k not in omit}
    columns = ", ".join(row)
    return f"INSERT INTO subscribers ({columns}) VALUES ({', '.join('?' for _ in row)})", tuple(row.values())


def constraint_tests(con):
    """Attempt five bad inserts and one defaults insert; roll every one back."""
    existing_phone = con.execute("SELECT phone FROM subscribers ORDER BY subscriber_id LIMIT 1").fetchone()[0]
    bad_inserts = {
        "fk_unknown_plan": subscriber_insert(subscriber_id="S9991", phone="9000000011", plan_id="P99"),
        "pk_duplicate": subscriber_insert(subscriber_id="S0001", phone="9000000012"),
        "unique_phone": subscriber_insert(subscriber_id="S9993", phone=existing_phone),
        "not_null_name": subscriber_insert(subscriber_id="S9994", phone="9000000014", name=None),
        "fk_unknown_subscriber": (
            "INSERT INTO tickets (ticket_id, subscriber_id, created_at, category, channel, priority, city, "
            "agent_id, resolution_hours, text) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            ("T9999", "S9999", "2026-10-31T10:00:00", "billing", "app", "Low", "Delhi", "A01", None, "test")),
    }
    results = []
    for name, (sql, params) in bad_inserts.items():
        try:
            con.execute(sql, params)
            raised, message = False, "no error raised"
        except sqlite3.IntegrityError as err:
            raised, message = True, str(err)
        con.rollback()
        results.append({"test": name, "raised": raised, "message": message})

    # Defaults: omit country and support_calls_30d, then read them back.
    sql, params = subscriber_insert(omit=("support_calls_30d",), subscriber_id="S9995", phone="9000000015")
    try:
        con.execute(sql, params)
        country, calls = con.execute(
            "SELECT country, support_calls_30d FROM subscribers WHERE subscriber_id = 'S9995'").fetchone()
        results.append({"test": "defaults", "raised": False,
                        "message": f"country={country};support_calls_30d={calls}"})
    except sqlite3.IntegrityError as err:
        results.append({"test": "defaults", "raised": True, "message": str(err)})
    con.rollback()
    return pd.DataFrame(results, columns=["test", "raised", "message"])


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    if DB_PATH.exists():
        DB_PATH.unlink()
    con = connect()
    try:
        build(con)
        counts_before = table_counts(con)
        tests = constraint_tests(con)
        counts_after = table_counts(con)
        assert counts_before.equals(counts_after), "a constraint test changed the table counts"
    finally:
        con.close()
    counts_after.to_csv(OUTPUT_DIR / "db_counts.csv", index=False, lineterminator="\n")
    tests.to_csv(OUTPUT_DIR / "constraint_tests.csv", index=False, lineterminator="\n")
    print(counts_after.to_string(index=False))
    print(tests.to_string(index=False))


if __name__ == "__main__":
    main()
