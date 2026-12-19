"""Part E1: validated ticket extraction with retry-on-feedback, measured at 1, 2 and 3 attempts.

Usage:  python part_e_extract.py
Writes extraction_tradeoff.csv, extraction_results.csv, prompt_cleaning.json, extraction_quality.json.
"""
import json
from pathlib import Path

import pandas as pd

from contract import build_prompt, check, clean_for_prompt, parse
from mock_llm import mock_extract

ROOT = Path(__file__).resolve().parent
OUTPUT_DIR = ROOT / "outputs"
SAMPLE_SIZE = 300
CATEGORY_TO_ISSUE = {"billing": "billing", "router": "technical", "roaming": "technical", "sim": "technical",
                     "cancellation": "cancellation", "other": "other"}


def extract(ticket_id, text, max_attempts):
    """Call the model until the reply parses and validates, or max_attempts is used up."""
    feedback = ""
    prompt_chars = 0
    failure = None
    for attempt in range(1, max_attempts + 1):
        prompt = build_prompt(text, feedback)
        prompt_chars += len(prompt)
        raw = mock_extract(prompt, ticket_id, attempt)
        try:
            result = parse(raw)
        except ValueError as err:
            failure = "parse"
            feedback = f"Your previous response was invalid: it was not a single JSON object ({err}). " \
                       "Reply with the JSON object only, no code fence and no prose."
            continue
        problems = check(result)
        if problems:
            failure = "validation"
            feedback = "Your previous response was invalid: " + "; ".join(problems) + "."
            continue
        return {"status": "accepted", "attempts": attempt, "failure_reason": "", "result": result,
                "prompt_chars": prompt_chars}
    return {"status": "rejected", "attempts": max_attempts, "failure_reason": failure, "result": None,
            "prompt_chars": prompt_chars}


def load_sample():
    tickets = pd.read_csv(ROOT / "data" / "clean" / "tickets.csv", keep_default_na=False)
    return tickets.sort_values("ticket_id").head(SAMPLE_SIZE).reset_index(drop=True)


def run(sample, max_attempts):
    rows = []
    for ticket in sample.itertuples(index=False):
        out = extract(ticket.ticket_id, clean_for_prompt(ticket.text), max_attempts)
        result = out["result"] or {}
        rows.append({"ticket_id": ticket.ticket_id, "status": out["status"], "attempts": out["attempts"],
                     "failure_reason": out["failure_reason"], "issue_type": result.get("issue_type", ""),
                     "urgency": result.get("urgency", ""), "prompt_chars": out["prompt_chars"],
                     "category": ticket.category})
    return pd.DataFrame(rows)


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    sample = load_sample()

    tradeoff, results = [], {}
    for max_attempts in (1, 2, 3):
        df = run(sample, max_attempts)
        results[max_attempts] = df
        tradeoff.append({"max_attempts": max_attempts, "accepted": int((df["status"] == "accepted").sum()),
                         "rejected": int((df["status"] == "rejected").sum()),
                         "mean_attempts": round(df["attempts"].sum() / len(df), 4),
                         "prompt_chars": int(df["prompt_chars"].sum())})
    tradeoff = pd.DataFrame(tradeoff)
    tradeoff.to_csv(OUTPUT_DIR / "extraction_tradeoff.csv", index=False, lineterminator="\n")

    chosen = results[2]
    chosen[["ticket_id", "status", "attempts", "failure_reason", "issue_type", "urgency"]].to_csv(
        OUTPUT_DIR / "extraction_results.csv", index=False, lineterminator="\n")

    before = int(sample["text"].str.len().sum())
    after = int(sample["text"].map(clean_for_prompt).str.len().sum())
    with open(OUTPUT_DIR / "prompt_cleaning.json", "w", encoding="utf-8") as f:
        json.dump({"chars_before": before, "chars_after": after,
                   "reduction_pct": round(100 * (before - after) / before, 2)}, f, indent=2)

    accepted = chosen[chosen["status"] == "accepted"]
    agreement = (accepted["issue_type"] == accepted["category"].map(CATEGORY_TO_ISSUE)).mean()
    with open(OUTPUT_DIR / "extraction_quality.json", "w", encoding="utf-8") as f:
        json.dump({"accepted": int(len(accepted)), "issue_type_agreement": round(float(agreement), 4)}, f, indent=2)

    print(tradeoff.to_string(index=False))
    print(chosen.groupby(["status", "attempts", "failure_reason"]).size())
    for name in ["prompt_cleaning.json", "extraction_quality.json"]:
        print((OUTPUT_DIR / name).read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
