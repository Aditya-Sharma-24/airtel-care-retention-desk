"""Part B, Task 4: reconcile the SQL answers with pandas and DuckDB, and copy the feature table.

Rounding note: SQLite's ROUND rounds a half away from zero, while pandas/NumPy round a half to the
even digit, so on an exact half the two engines can differ by exactly 0.01 (e.g. the q08 row of S1861 is
-15.63 in SQLite and -15.62 in pandas). abs(-15.63 - -15.62) is 0.010000000000001563 in floating point,
so numeric columns are compared with abs(a - b) <= 0.01 + 1e-9, not a literal <= 0.01.

Usage (after build_db.py and run_queries.py):  python part_b_reconcile.py
Writes outputs/subscriber_features.csv, sql_pandas_reconciliation.csv, q01_unpaged_rows.txt and
engine_comparison.csv.
"""
import re
import shutil
import sqlite3
import time
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
CLEAN_DIR = DATA_DIR / "clean"
OUTPUT_DIR = ROOT / "outputs"
DB_PATH = DATA_DIR / "care.db"
TOLERANCE = 0.01 + 1e-9


def named_queries():
    text = (ROOT / "queries.sql").read_text(encoding="utf-8")
    parts = re.split(r"^-- name: (\w+)\s*$", text, flags=re.M)
    return {name: sql.strip().rstrip(";") for name, sql in zip(parts[1::2], parts[2::2])}


def connect():
    con = sqlite3.connect(DB_PATH)
    con.execute("PRAGMA foreign_keys = ON")
    return con


def load_frames():
    return {
        "plans": pd.read_csv(DATA_DIR / "plans.csv"),
        "subscribers": pd.read_csv(CLEAN_DIR / "subscribers.csv", dtype={"phone": str}),
        "tickets": pd.read_csv(CLEAN_DIR / "tickets.csv"),
        "monthly_usage": pd.read_csv(CLEAN_DIR / "monthly_usage.csv"),
    }


# --------------------------------------------------------------------------- pandas versions
def pd_q02(f):
    merged = f["subscribers"].merge(f["plans"], on="plan_id", how="inner")
    out = merged.groupby("plan_id").agg(subscribers=("subscriber_id", "count"),
                                        avg_charges_inr=("monthly_charges_inr", "mean"),
                                        churned=("churned", "sum")).reset_index()
    out["churn_rate_pct"] = 100.0 * out["churned"] / out["subscribers"]
    out["avg_charges_inr"] = out["avg_charges_inr"].round(2)
    out["churn_rate_pct"] = out["churn_rate_pct"].round(2)
    return out[["plan_id", "subscribers", "avg_charges_inr", "churn_rate_pct"]].sort_values("plan_id")


def pd_q03(f):
    merged = f["plans"].merge(f["subscribers"], on="plan_id", how="left")
    out = merged.groupby(["plan_id", "plan_name"])["subscriber_id"].count().reset_index(name="subscribers")
    return out.sort_values("plan_id")


def pd_q05(f):
    t = f["tickets"]
    billing = set(t.loc[t["category"] == "billing", "subscriber_id"])
    router = set(t.loc[t["category"] == "router", "subscriber_id"])
    return pd.DataFrame([{"n_union_all": len(billing) + len(router), "n_union": len(billing | router),
                          "n_intersect": len(billing & router), "n_billing_only": len(billing - router)}])


def pd_q07(f):
    s = f["subscribers"].sort_values(["city", "monthly_charges_inr", "subscriber_id"],
                                     ascending=[True, False, True]).copy()
    by_city = s.groupby("city")["monthly_charges_inr"]
    s["row_num"] = s.groupby("city").cumcount() + 1
    s["rnk"] = by_city.rank(method="min", ascending=False).astype(int)
    s["dense_rnk"] = by_city.rank(method="dense", ascending=False).astype(int)
    s["city_avg_charges_inr"] = by_city.transform("mean").round(2)
    s = s[s["row_num"] <= 3]
    return s[["city", "subscriber_id", "monthly_charges_inr", "row_num", "rnk", "dense_rnk",
              "city_avg_charges_inr"]].sort_values(["city", "row_num"])


def pd_q08(f):
    u = f["monthly_usage"].sort_values(["subscriber_id", "month"]).copy()
    grouped = u.groupby("subscriber_id")["data_gb"]
    u["usage_sep_gb"] = grouped.shift(1)
    u["usage_3m_avg_gb"] = grouped.transform(lambda x: x.rolling(3, min_periods=1).mean()).round(2)
    u["usage_change_pct"] = (100.0 * (u["data_gb"] - u["usage_sep_gb"]) / u["usage_sep_gb"]).round(2)
    u = u[u["month"] == "2026-10"].rename(columns={"data_gb": "usage_oct_gb"})
    return u[["subscriber_id", "usage_oct_gb", "usage_sep_gb", "usage_change_pct", "usage_3m_avg_gb"]]


PANDAS_VERSIONS = {"q02_plan_summary": pd_q02, "q03_plan_leftjoin": pd_q03, "q05_set_operations": pd_q05,
                   "q07_top_per_city": pd_q07, "q08_usage_trend": pd_q08}


def run_duckdb(sql, frames):
    con = duckdb.connect()
    for name, frame in frames.items():
        con.register(name, frame)
    result = con.sql(sql).df()
    con.close()
    return result


# --------------------------------------------------------------------------- comparison
def frames_match(a, b):
    """Same shape and columns; numbers within TOLERANCE (NaN equals NaN); text equal."""
    a, b = a.reset_index(drop=True), b.reset_index(drop=True)
    if a.shape != b.shape or list(a.columns) != list(b.columns):
        return False
    for column in a.columns:
        x, y = a[column], b[column]
        if pd.api.types.is_numeric_dtype(x) and pd.api.types.is_numeric_dtype(y):
            if not np.isclose(x.astype(float), y.astype(float), atol=TOLERANCE, rtol=0, equal_nan=True).all():
                return False
        elif not (x.astype(str) == y.astype(str)).all():
            return False
    return True


def timed(fn, repeats=5):
    best = float("inf")
    for _ in range(repeats):
        start = time.perf_counter()
        fn()
        best = min(best, time.perf_counter() - start)
    return best


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    # Part D trains on this exact file, in this row order.
    shutil.copyfile(OUTPUT_DIR / "sql_q09_features.csv", OUTPUT_DIR / "subscriber_features.csv")

    queries = named_queries()
    frames = load_frames()
    rows = []
    for name, fn in PANDAS_VERSIONS.items():
        sql_df = pd.read_csv(OUTPUT_DIR / f"sql_{name}.csv")
        other = fn(frames)
        rows.append({"query": name, "engine": "pandas", "rows_sql": len(sql_df), "rows_other": len(other),
                     "match": frames_match(sql_df, other)})
    sql_q07 = pd.read_csv(OUTPUT_DIR / "sql_q07_top_per_city.csv")
    duck_q07 = run_duckdb(queries["q07_top_per_city"], frames)
    rows.append({"query": "q07_top_per_city", "engine": "duckdb", "rows_sql": len(sql_q07),
                 "rows_other": len(duck_q07), "match": frames_match(sql_q07, duck_q07)})
    reconciliation = pd.DataFrame(rows, columns=["query", "engine", "rows_sql", "rows_other", "match"])
    reconciliation.to_csv(OUTPUT_DIR / "sql_pandas_reconciliation.csv", index=False, lineterminator="\n")

    # q01 without its paging clause.
    unpaged = re.sub(r"\s+LIMIT\s+\d+\s+OFFSET\s+\d+\s*$", "", queries["q01_filter"], flags=re.I)
    con = connect()
    try:
        n_unpaged = len(con.execute(unpaged).fetchall())
        (OUTPUT_DIR / "q01_unpaged_rows.txt").write_text(f"{n_unpaged}\n", encoding="utf-8")

        timings = []
        for name in ["q07_top_per_city", "q08_usage_trend"]:
            sql = queries[name]
            timings.append({"engine": "sqlite", "query": name,
                            "seconds": timed(lambda: con.execute(sql).fetchall())})
            timings.append({"engine": "pandas", "query": name,
                            "seconds": timed(lambda: PANDAS_VERSIONS[name](frames))})
            timings.append({"engine": "duckdb", "query": name,
                            "seconds": timed(lambda: run_duckdb(sql, frames))})
    finally:
        con.close()
    engine = pd.DataFrame(timings, columns=["engine", "query", "seconds"])
    engine["seconds"] = engine["seconds"].round(6)
    engine.to_csv(OUTPUT_DIR / "engine_comparison.csv", index=False, lineterminator="\n")

    print(reconciliation.to_string(index=False))
    print("q01 without LIMIT/OFFSET:", n_unpaged)
    print(engine.to_string(index=False))


if __name__ == "__main__":
    main()
