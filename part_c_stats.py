"""Part C: descriptive statistics, sampling, CLT, hypothesis tests, intervals and error rates.

Usage:  python part_c_stats.py
Reads data/clean/tickets.csv and data/agents.csv; writes descriptives.csv, outliers.csv, sampling.csv,
clt.json, hypothesis_tests.csv, confidence_intervals.csv and error_rates.csv under outputs/.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parent
OUTPUT_DIR = ROOT / "outputs"
ALPHA = 0.05
METROS = ["Bengaluru", "Delhi", "Hyderabad", "Mumbai"]


def load_closed_tickets():
    """Closed tickets (non-empty resolution_hours) in the row order of data/clean/tickets.csv."""
    tickets = pd.read_csv(ROOT / "data" / "clean" / "tickets.csv", parse_dates=["created_at"])
    return tickets[tickets["resolution_hours"].notna()].reset_index(drop=True)


def write_csv(df, name):
    df.to_csv(OUTPUT_DIR / name, index=False, lineterminator="\n")


# --------------------------------------------------------------------------- Task 1
def descriptives(hours):
    q1, q3 = hours.quantile(0.25), hours.quantile(0.75)
    values = {"n": len(hours), "mean": hours.mean(), "median": hours.median(),
              "std_sample": hours.std(ddof=1), "std_population": hours.std(ddof=0),
              "skew": hours.skew(), "q1": q1, "q3": q3}
    return pd.DataFrame({"metric": list(values), "value": [int(v) if k == "n" else round(float(v), 4)
                                                     for k, v in values.items()]}, dtype=object)


def outliers(hours):
    q1, q3 = hours.quantile(0.25), hours.quantile(0.75)
    iqr = q3 - q1
    rows = [{"method": "iqr", "parameter": k, "count": int((hours > q3 + k * iqr).sum())} for k in (1.0, 1.5, 3.0)]
    z = (hours - hours.mean()) / hours.std(ddof=0)
    rows.append({"method": "zscore", "parameter": 3.0, "count": int((z.abs() > 3).sum())})
    return pd.DataFrame(rows, columns=["method", "parameter", "count"])


# --------------------------------------------------------------------------- Task 2
def city_tvd(sample, population):
    p = population["city"].value_counts(normalize=True)
    q = sample["city"].value_counts(normalize=True).reindex(p.index, fill_value=0.0)
    return 0.5 * float((p - q).abs().sum())


def sampling(df):
    mu = df["resolution_hours"].mean()
    samples = {
        "srs": df.sample(400, random_state=7),
        "stratified": df.groupby("city", group_keys=False).sample(frac=400 / len(df), random_state=7),
        "convenience": df.sort_values(["city", "ticket_id"]).head(400),
    }
    return pd.DataFrame([{"method": name, "n": len(s),
                          "mean_error": round(abs(s["resolution_hours"].mean() - mu), 4),
                          "city_tvd": round(city_tvd(s, df), 4)} for name, s in samples.items()])


def clt(values, n_samples=500, size=50, seed=42):
    rng = np.random.default_rng(seed)
    means = np.array([rng.choice(values, size=size, replace=True).mean() for _ in range(n_samples)])
    empirical = float(np.std(means, ddof=1))
    theoretical = float(np.std(values, ddof=0) / np.sqrt(size))
    return {"empirical_sd_of_means": round(empirical, 4), "theoretical_se": round(theoretical, 4),
            "ratio": round(empirical / theoretical, 4), "skew_of_means": round(float(pd.Series(means).skew()), 4),
            "skew_of_population": round(float(pd.Series(values).skew()), 4)}


# --------------------------------------------------------------------------- Task 3
def decision(p_value):
    return "reject_H0" if p_value < ALPHA else "fail_to_reject_H0"


def one_sample_t(x, mu0):
    x = np.asarray(x, dtype=float)
    n = len(x)
    t = (x.mean() - mu0) / (x.std(ddof=1) / np.sqrt(n))
    return t, n - 1, 2 * stats.t.sf(abs(t), n - 1)


def hypothesis_tests(df, agents):
    rows = []
    hours = df["resolution_hours"].to_numpy()

    t, dof, p = one_sample_t(hours, 24)
    rows.append(("T1", "one-sample t: mean resolution_hours = 24 (two-sided)", t, dof, p))

    weekday_mask = df["created_at"].dt.day_of_week < 5
    a, b = hours[weekday_mask.to_numpy()], hours[~weekday_mask.to_numpy()]
    se = np.sqrt(a.var(ddof=1) / len(a) + b.var(ddof=1) / len(b))
    t = (a.mean() - b.mean()) / se
    dof = len(a) + len(b) - 2  # deliberate simplification stated in the brief
    rows.append(("T2", "two-sample t (Welch SE, df n1+n2-2): weekday vs weekend mean resolution_hours",
                 t, dof, 2 * stats.t.sf(abs(t), dof)))

    diff = (agents["hours_before"] - agents["hours_after"]).to_numpy()
    t, dof, p = one_sample_t(diff, 0)
    rows.append(("T3", "paired t: agent hours_before - hours_after, mean difference = 0", t, dof, p))

    metro = df[df["city"].isin(METROS)]
    groups = [metro.loc[metro["city"] == c, "resolution_hours"] for c in METROS]
    f_stat, p = stats.f_oneway(*groups)
    rows.append(("T4", "one-way ANOVA: equal mean resolution_hours in Bengaluru, Delhi, Hyderabad, Mumbai",
                 f_stat, len(METROS) - 1, p))

    table = pd.crosstab(metro["city"], metro["channel"])
    chi2, p, dof, _ = stats.chi2_contingency(table)
    rows.append(("T5", "chi-square independence: metro city vs channel", chi2, dof, p))

    return pd.DataFrame([{"test_id": tid, "description": desc, "statistic": round(float(stat), 4),
                          "df": int(dof), "p_value": float(p), "decision": decision(p)}
                         for tid, desc, stat, dof, p in rows])


# --------------------------------------------------------------------------- Task 4
def confidence_intervals(df):
    rows = []
    for city in METROS:
        x = df.loc[df["city"] == city, "resolution_hours"]
        n, mean, s = len(x), x.mean(), x.std(ddof=1)
        half = stats.t.ppf(0.975, n - 1) * s / np.sqrt(n)
        rows.append({"city": city, "n": n, "mean": round(mean, 4), "ci_low": round(mean - half, 4),
                     "ci_high": round(mean + half, 4)})
    return pd.DataFrame(rows)


def error_rates(values, scenarios=((24, 40), (28, 40), (24, 160), (28, 160)), studies=2000, mu0=24):
    rows = []
    for true_mean, n in scenarios:
        population = values - values.mean() + true_mean
        rng = np.random.default_rng(11)  # fresh generator per scenario
        critical = stats.t.ppf(0.975, n - 1)
        rejections = 0
        for _ in range(studies):
            sample = rng.choice(population, size=n, replace=True)
            t = (sample.mean() - mu0) / (sample.std(ddof=1) / np.sqrt(n))
            rejections += abs(t) > critical
        rows.append({"true_mean": true_mean, "sample_size": n, "rejection_rate": rejections / studies})
    return pd.DataFrame(rows)


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    df = load_closed_tickets()
    hours = df["resolution_hours"]
    agents = pd.read_csv(ROOT / "data" / "agents.csv")

    write_csv(descriptives(hours), "descriptives.csv")
    write_csv(outliers(hours), "outliers.csv")
    write_csv(sampling(df), "sampling.csv")
    with open(OUTPUT_DIR / "clt.json", "w", encoding="utf-8") as f:
        json.dump(clt(hours.to_numpy()), f, indent=2)
    write_csv(hypothesis_tests(df, agents), "hypothesis_tests.csv")
    write_csv(confidence_intervals(df), "confidence_intervals.csv")
    write_csv(error_rates(hours.to_numpy()), "error_rates.csv")

    for name in ["descriptives.csv", "outliers.csv", "sampling.csv", "clt.json", "hypothesis_tests.csv",
                 "confidence_intervals.csv", "error_rates.csv"]:
        print(f"== {name}\n" + (OUTPUT_DIR / name).read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
