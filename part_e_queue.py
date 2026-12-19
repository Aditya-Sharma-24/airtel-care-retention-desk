"""Part E5: urgency-only versus risk-aware priority queues of 25 tickets.

Usage (after part_e_extract.py and part_d_model.py):  python part_e_queue.py
Writes outputs/priority_queue.csv and outputs/queue_evaluation.json.
"""
import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent
OUTPUT_DIR = ROOT / "outputs"
QUEUE_SIZE = 25
URGENCY_ORDER = {"urgent": 0, "normal": 1, "low": 2}
BAND_ORDER = {"High": 0, "Medium": 1, "Low": 2}


def load_candidates():
    extractions = pd.read_csv(OUTPUT_DIR / "extraction_results.csv", keep_default_na=False)
    accepted = extractions[extractions["status"] == "accepted"]
    tickets = pd.read_csv(ROOT / "data" / "clean" / "tickets.csv", usecols=["ticket_id", "subscriber_id",
                                                                               "created_at"])
    scores = pd.read_csv(OUTPUT_DIR / "churn_scores.csv")
    return (accepted.merge(tickets, on="ticket_id", how="inner")
            .merge(scores, on="subscriber_id", how="left"))


def build_queue(df, risk_aware):
    """Sort on the whole key tuple; ticket_id is unique, so no tie remains."""
    def key(row):
        base = (URGENCY_ORDER[row.urgency],)
        if risk_aware:
            base += (BAND_ORDER[row.risk_band],)
        return base + (row.created_at, row.ticket_id)

    ordered = sorted(df.itertuples(index=False), key=key)[:QUEUE_SIZE]
    return pd.DataFrame(ordered, columns=df.columns)


def churn_rate(queue, churned):
    subscribers = queue["subscriber_id"].unique()
    return len(subscribers), float(churned.loc[subscribers].mean())


def main():
    df = load_candidates()
    churned = pd.read_csv(OUTPUT_DIR / "subscriber_features.csv", index_col="subscriber_id")["churned"]

    urgency_only = build_queue(df, risk_aware=False)
    risk_aware = build_queue(df, risk_aware=True)
    risk_aware[["ticket_id", "subscriber_id", "urgency", "issue_type", "risk_band", "churn_probability"]].to_csv(
        OUTPUT_DIR / "priority_queue.csv", index=False, lineterminator="\n")

    base = float(churned.mean())
    u_n, u_rate = churn_rate(urgency_only, churned)
    r_n, r_rate = churn_rate(risk_aware, churned)
    evaluation = {"base_churn_rate": round(base, 4),
                  "urgency_only_distinct_subscribers": u_n, "urgency_only_churn_rate": round(u_rate, 4),
                  "risk_aware_distinct_subscribers": r_n, "risk_aware_churn_rate": round(r_rate, 4),
                  "risk_aware_lift": round(r_rate / base, 2),
                  "urgency_only_low_band_tickets": int((urgency_only["risk_band"] == "Low").sum())}
    with open(OUTPUT_DIR / "queue_evaluation.json", "w", encoding="utf-8") as f:
        json.dump(evaluation, f, indent=2)

    print(risk_aware[["ticket_id", "subscriber_id", "urgency", "issue_type", "risk_band",
                      "churn_probability"]].head().to_string(index=False))
    print(json.dumps(evaluation, indent=2))


if __name__ == "__main__":
    main()
