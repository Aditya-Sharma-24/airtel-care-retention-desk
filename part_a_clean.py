"""Part A, Tasks 3-6: audit, validate and clean the raw exports; measure the imputation choice.

Usage:  python part_a_clean.py
Writes data/clean/{subscribers,tickets,monthly_usage}.csv and, under outputs/,
audit_report.csv, validation_report.csv, rejected_rows.csv, clean_log.json and
imputation_experiment.csv.
"""
import hashlib
import json
import random
from pathlib import Path

import pandas as pd

from mock_api import MockTicketAPI
from part_a_ingest import fetch_all
from schema_check import SCHEMA, validate_record

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
CLEAN_DIR = DATA_DIR / "clean"
OUTPUT_DIR = ROOT / "outputs"

MISSING_VALUES = {"", "NA", "null", "None"}
TICKET_COLUMNS = ["ticket_id", "subscriber_id", "created_at", "category", "channel", "priority", "city",
                  "agent_id", "resolution_hours", "text"]
CLEAN_COLUMNS = ["subscriber_id", "name", "phone", "city", "plan_id", "contract", "tenure_months",
                 "monthly_charges_inr", "support_calls_30d", "autopay", "signup_date", "cancellation_reason",
                 "retention_offer_declined", "churned", "tenure_months_imputed", "monthly_charges_inr_imputed",
                 "support_calls_30d_imputed", "billing_mismatch", "signup_date_invalid"]
INT_COLUMNS = ["tenure_months", "support_calls_30d", "retention_offer_declined", "churned"]


def read_raw(name):
    """Read a raw CSV with every value as a string, so placeholders stay visible."""
    return pd.read_csv(DATA_DIR / name, dtype=str, keep_default_na=False)


def write_csv(df, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False, lineterminator="\n", encoding="utf-8")


def is_missing(series):
    """True where a value is empty after trimming or is one of the placeholders."""
    return series.astype(str).str.strip().isin(MISSING_VALUES)


# --------------------------------------------------------------------------- Task 3: audit
def audit_subscribers(raw, plans):
    """Return the 14 audit checks (check, value) in the brief's order."""
    checks = []

    def add(name, value):
        checks.append({"check": name, "value": int(value)})

    add("rows", len(raw))
    add("exact_duplicate_rows", raw.duplicated().sum())
    add("key_duplicate_rows_after_exact", raw.drop_duplicates().duplicated(subset=["subscriber_id"]).sum())
    for column in ["tenure_months", "monthly_charges_inr", "support_calls_30d", "plan_id"]:
        add(f"missing_{column}", is_missing(raw[column]).sum())
    # Distinct raw strings: whitespace and case deliberately preserved.
    add("contract_distinct_raw", raw["contract"].nunique())
    add("city_distinct_raw", raw["city"].nunique())

    tenure = pd.to_numeric(raw["tenure_months"], errors="coerce")
    charges = pd.to_numeric(raw["monthly_charges_inr"], errors="coerce")
    total = pd.to_numeric(raw["total_billed_inr"], errors="coerce")
    add("tenure_out_of_range", (tenure.notna() & ~tenure.between(1, 72)).sum())
    add("monthly_charges_not_positive", (charges <= 0).sum())
    comparable = tenure.between(1, 72) & (charges > 0) & total.notna()
    add("billing_total_mismatch", (total[comparable] != tenure[comparable] * charges[comparable]).sum())
    add("unparseable_signup_date", pd.to_datetime(raw["signup_date"], errors="coerce").isna().sum())
    known = set(plans["plan_id"])
    add("unknown_plan_id", (~is_missing(raw["plan_id"]) & ~raw["plan_id"].isin(known)).sum())
    return pd.DataFrame(checks, columns=["check", "value"])


# --------------------------------------------------------------------------- Task 4: validation
def validation_rows(records, stage):
    """Count every (field, rule) violation over the records plus the rows-with-any row."""
    counts, rows_with_any = {}, 0
    for record in records:
        violations = validate_record(record, SCHEMA)
        rows_with_any += bool(violations)
        for field, rule in violations:
            counts[(field, rule)] = counts.get((field, rule), 0) + 1
    rows = [{"stage": stage, "field": f, "rule": r, "violations": n} for (f, r), n in sorted(counts.items())]
    rows.append({"stage": stage, "field": "ALL", "rule": "rows_with_any_violation", "violations": rows_with_any})
    return rows


# --------------------------------------------------------------------------- Task 5: cleaning rules
def step1_trim(df):
    df = df.copy()
    for column in df.columns:
        df[column] = df[column].str.strip().str.replace(r"\s+", " ", regex=True)
    return df


def step2_missing(df):
    df = df.copy()
    for column in df.columns:
        if column != "cancellation_reason":  # an empty reason is legitimate: no cancellation
            df[column] = df[column].mask(df[column].isin(MISSING_VALUES))
    return df


def step3_normalise(df):
    df = df.copy()
    df["name"] = df["name"].str.title()
    df["phone"] = df["phone"].str.replace(r"\D", "", regex=True).str[-10:]
    df["contract"] = (df["contract"].str.lower().str.replace(" ", "-", regex=False)
                      .replace({"mnth-to-month": "month-to-month"}))
    df["city"] = df["city"].str.title()
    return df


def step4_deduplicate(df):
    """Drop exact duplicates, then keep the latest last_updated per subscriber_id."""
    before = len(df)
    df = df.drop_duplicates(keep="first").reset_index(drop=True)
    exact = before - len(df)
    df["_pos"] = range(len(df))
    # Stable sort by (last_updated, file position): the last row per key is the latest,
    # and on a tie the one later in the file.
    kept = (df.sort_values(["last_updated", "_pos"], kind="stable")
            .drop_duplicates(subset=["subscriber_id"], keep="last")
            .sort_values("_pos"))
    stale = len(df) - len(kept)
    return kept.drop(columns="_pos").reset_index(drop=True), exact, stale


def step5_reject_plans(df, known_plans):
    missing = df["plan_id"].isna()
    unknown = ~missing & ~df["plan_id"].isin(known_plans)
    rejected = pd.concat([
        pd.DataFrame({"entity": "subscriber", "record_id": df.loc[missing, "subscriber_id"],
                      "reason": "missing_plan_id"}),
        pd.DataFrame({"entity": "subscriber", "record_id": df.loc[unknown, "subscriber_id"],
                      "reason": "unknown_plan_id"}),
    ], ignore_index=True)
    return df[~missing & ~unknown].reset_index(drop=True), rejected


def step6_numeric(df):
    df = df.copy()
    for column in ["tenure_months", "monthly_charges_inr", "support_calls_30d", "total_billed_inr",
                   "retention_offer_declined", "churned"]:
        df[column] = pd.to_numeric(df[column], errors="coerce")
    df.loc[~df["tenure_months"].between(1, 72), "tenure_months"] = float("nan")
    df.loc[df["monthly_charges_inr"] <= 0, "monthly_charges_inr"] = float("nan")
    return df


def step7_impute(df):
    df = df.copy()
    for column in ["tenure_months", "monthly_charges_inr", "support_calls_30d"]:
        df[f"{column}_imputed"] = df[column].isna()
    df["tenure_months"] = df["tenure_months"].fillna(df["tenure_months"].median())
    df["support_calls_30d"] = df["support_calls_30d"].fillna(df["support_calls_30d"].median())
    plan_median = df.groupby("plan_id")["monthly_charges_inr"].transform("median")
    df["monthly_charges_inr"] = df["monthly_charges_inr"].fillna(plan_median)
    return df


def step8_dates(df):
    df = df.copy()
    parsed = pd.to_datetime(df["signup_date"], errors="coerce")
    df["signup_date_invalid"] = parsed.isna()
    df["signup_date"] = parsed.dt.strftime("%Y-%m-%d").fillna("")
    return df


def step9_billing(df):
    df = df.copy()
    comparable = ~df["tenure_months_imputed"] & ~df["monthly_charges_inr_imputed"]
    expected = df["tenure_months"] * df["monthly_charges_inr"]
    df["billing_mismatch"] = comparable & (df["total_billed_inr"] != expected)
    return df


def step10_finalise(df):
    df = df.sort_values("subscriber_id").reset_index(drop=True)
    for column in INT_COLUMNS:
        df[column] = df[column].astype(int)
    df["cancellation_reason"] = df["cancellation_reason"].fillna("")
    return df[CLEAN_COLUMNS]


def clean_subscribers(raw, known_plans):
    """Apply the ten rules in order; return (clean frame, rejected rows, counters)."""
    df = step3_normalise(step2_missing(step1_trim(raw)))
    df, exact, stale = step4_deduplicate(df)
    df, rejected = step5_reject_plans(df, known_plans)
    df = step9_billing(step8_dates(step7_impute(step6_numeric(df))))
    clean = step10_finalise(df)
    log = {
        "exact_duplicates_dropped": exact,
        "stale_key_duplicates_dropped": stale,
        "rejected_subscribers": len(rejected),
        "imputed_tenure_months": int(clean["tenure_months_imputed"].sum()),
        "imputed_monthly_charges_inr": int(clean["monthly_charges_inr_imputed"].sum()),
        "imputed_support_calls_30d": int(clean["support_calls_30d_imputed"].sum()),
        "billing_mismatch_flagged": int(clean["billing_mismatch"].sum()),
        "signup_date_invalid_flagged": int(clean["signup_date_invalid"].sum()),
    }
    return clean, rejected, log


def clean_tickets(valid_ids):
    rows, _ = fetch_all(MockTicketAPI(str(DATA_DIR / "ticket_store.json")), sleep=lambda s: None)
    tickets = pd.DataFrame(rows, columns=TICKET_COLUMNS)
    orphan = ~tickets["subscriber_id"].isin(valid_ids)
    rejected = pd.DataFrame({"entity": "ticket", "record_id": tickets.loc[orphan, "ticket_id"],
                             "reason": "orphan_subscriber"})
    tickets = tickets[~orphan].copy()
    tickets["created_at"] = pd.to_datetime(tickets["created_at"]).dt.strftime("%Y-%m-%dT%H:%M:%S")
    return tickets.sort_values("ticket_id").reset_index(drop=True), rejected


def clean_usage(valid_ids):
    usage = read_raw("monthly_usage.csv")
    orphan = ~usage["subscriber_id"].isin(valid_ids)
    rejected = pd.DataFrame({"entity": "monthly_usage",
                             "record_id": usage.loc[orphan, "subscriber_id"] + "|" + usage.loc[orphan, "month"],
                             "reason": "orphan_subscriber"})
    return usage[~orphan].reset_index(drop=True), rejected


def run_cleaning():
    """One full, repeatable cleaning run. Returns the log counters and the rejected rows."""
    raw = read_raw("raw_subscribers.csv")
    known_plans = set(read_raw("plans.csv")["plan_id"])
    subscribers, rejected_subs, log = clean_subscribers(raw, known_plans)
    valid_ids = set(subscribers["subscriber_id"])
    tickets, rejected_tickets = clean_tickets(valid_ids)
    usage, rejected_usage = clean_usage(valid_ids)

    write_csv(subscribers, CLEAN_DIR / "subscribers.csv")
    write_csv(tickets, CLEAN_DIR / "tickets.csv")
    write_csv(usage, CLEAN_DIR / "monthly_usage.csv")

    log.update({"subscribers_out": len(subscribers), "tickets_out": len(tickets), "usage_rows_out": len(usage),
                "rejected_tickets": len(rejected_tickets), "rejected_usage_rows": len(rejected_usage)})
    rejected = pd.concat([rejected_subs, rejected_tickets, rejected_usage], ignore_index=True)
    return log, rejected


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


# --------------------------------------------------------------------------- Task 6: imputation cost
def imputation_experiment(clean, n_hidden=200, seed=7):
    """MAE (INR) of three ways to fill 200 hidden, genuinely observed charges."""
    observed = clean[~clean["monthly_charges_inr_imputed"]].sort_values("subscriber_id").reset_index(drop=True)
    rng = random.Random(seed)
    hidden = rng.sample(range(len(observed)), n_hidden)
    mask = observed.index.isin(hidden)
    known, target = observed[~mask], observed[mask]
    truth = target["monthly_charges_inr"]
    plan_median = known.groupby("plan_id")["monthly_charges_inr"].median()
    predictions = {
        "global_mean": pd.Series(known["monthly_charges_inr"].mean(), index=target.index),
        "global_median": pd.Series(known["monthly_charges_inr"].median(), index=target.index),
        "plan_median": target["plan_id"].map(plan_median),
    }
    return pd.DataFrame([{"strategy": name, "mae_inr": round(float((pred - truth).abs().mean()), 4)}
                         for name, pred in predictions.items()])


def main():
    raw = read_raw("raw_subscribers.csv")
    plans = read_raw("plans.csv")

    audit = audit_subscribers(raw, plans)
    write_csv(audit, OUTPUT_DIR / "audit_report.csv")

    log, rejected = run_cleaning()
    hash1 = sha256(CLEAN_DIR / "subscribers.csv")
    log, rejected = run_cleaning()  # second full run: the output must be byte-identical
    hash2 = sha256(CLEAN_DIR / "subscribers.csv")
    log["sha256_run1"], log["sha256_run2"] = hash1, hash2
    write_csv(rejected, OUTPUT_DIR / "rejected_rows.csv")
    with open(OUTPUT_DIR / "clean_log.json", "w", encoding="utf-8") as f:
        json.dump(log, f, indent=2)

    clean = pd.read_csv(CLEAN_DIR / "subscribers.csv", dtype=str, keep_default_na=False)
    validation = validation_rows(raw.to_dict("records"), "raw") + validation_rows(clean.to_dict("records"), "clean")
    write_csv(pd.DataFrame(validation, columns=["stage", "field", "rule", "violations"]),
              OUTPUT_DIR / "validation_report.csv")

    clean_typed = pd.read_csv(CLEAN_DIR / "subscribers.csv")
    write_csv(imputation_experiment(clean_typed), OUTPUT_DIR / "imputation_experiment.csv")

    print(audit.to_string(index=False))
    print(json.dumps(log, indent=2))


if __name__ == "__main__":
    main()
