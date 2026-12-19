"""Part D: churn model, leakage check, model comparison, imbalance handling and a rupee threshold.

Usage:  python part_d_model.py   (reads outputs/subscriber_features.csv; every random choice uses 42)
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTE
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict, cross_validate, train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

ROOT = Path(__file__).resolve().parent
OUTPUT_DIR = ROOT / "outputs"
SEED = 42
NUMERIC = ["tenure_months", "monthly_charges_inr", "support_calls_30d", "autopay", "tickets_90d",
           "avg_resolution_hours", "high_priority_tickets", "usage_change_pct", "usage_3m_avg_gb"]
CATEGORICAL = ["line", "contract"]
LEAK_COLUMNS = ["retention_offer_declined", "cancellation_reason"]
TARGET = "churned"
LEAK_AUC_FLAG = 0.90

# Outreach economics (INR).
CONTACT_COST_INR = 500
RETENTION_RATE = 0.35
RETAINED_VALUE_INR = 4800
THRESHOLDS = [round(0.10 + 0.05 * i, 2) for i in range(13)]  # 0.10, 0.15, ..., 0.70


def write_csv(df, name):
    df.to_csv(OUTPUT_DIR / name, index=False, lineterminator="\n")


def write_json(obj, name):
    with open(OUTPUT_DIR / name, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2)


def load_features():
    """Feature table in file order (by subscriber_id); empty counts mean no ticket."""
    df = pd.read_csv(OUTPUT_DIR / "subscriber_features.csv")
    df[["tickets_90d", "high_priority_tickets"]] = df[["tickets_90d", "high_priority_tickets"]].fillna(0)
    df["cancellation_reason"] = df["cancellation_reason"].notna().astype(int)  # "is not empty" indicator
    return df


def encode(df, extra=()):
    X = pd.get_dummies(df[NUMERIC + CATEGORICAL], columns=CATEGORICAL, drop_first=True).astype(float)
    for column in extra:
        X[column] = df[column].astype(float)
    return X


def split(X, y):
    return train_test_split(X, y, test_size=0.2, random_state=SEED, stratify=y)


def lr_model(**kwargs):
    return LogisticRegression(max_iter=1000, random_state=SEED, **kwargs)


def pipeline(model):
    return make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), model)


def cv():
    return StratifiedKFold(5, shuffle=True, random_state=SEED)


def scores(y_true, y_pred, y_prob):
    return {"accuracy": accuracy_score(y_true, y_pred), "precision": precision_score(y_true, y_pred, zero_division=0),
            "recall": recall_score(y_true, y_pred), "f1": f1_score(y_true, y_pred),
            "roc_auc": roc_auc_score(y_true, y_prob)}


# --------------------------------------------------------------------------- Task 1
def split_and_baseline(y_train, y_test):
    lazy = np.zeros(len(y_test), dtype=int)  # "does not churn" for everyone
    return {"train_rows": int(len(y_train)), "test_rows": int(len(y_test)),
            "train_churners": int(y_train.sum()), "test_churners": int(y_test.sum()),
            "lazy_accuracy": round(accuracy_score(y_test, lazy), 4),
            "lazy_recall": round(recall_score(y_test, lazy, zero_division=0), 4)}


# --------------------------------------------------------------------------- Task 2
def leakage_scan(df):
    rows = []
    for column in NUMERIC + LEAK_COLUMNS:
        x = df[column].fillna(df[column].median())
        auc = roc_auc_score(df[TARGET], x)
        auc = max(auc, 1 - auc)  # direction-free
        rows.append({"feature": column, "single_feature_auc": round(auc, 4), "flagged": auc >= LEAK_AUC_FLAG})
    return pd.DataFrame(rows)


def leakage_model_comparison(df, y):
    rows = []
    for variant, extra in [("clean", ()), ("with_leaks", LEAK_COLUMNS)]:
        X_train, X_test, y_train, y_test = split(encode(df, extra), y)
        model = pipeline(lr_model()).fit(X_train, y_train)
        coefs = np.abs(model[-1].coef_[0])
        largest = coefs.max()
        others = np.delete(coefs, coefs.argmax())
        rows.append({"variant": variant,
                     "test_auc": round(roc_auc_score(y_test, model.predict_proba(X_test)[:, 1]), 4),
                     "largest_abs_coefficient": round(float(largest), 4),
                     "median_abs_other_coefficients": round(float(np.median(others)), 4)})
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- Task 3
def candidate_models():
    models = {"lr": lr_model()}
    for k in (3, 5, 7, 9, 11):
        models[f"knn_k{k}"] = KNeighborsClassifier(n_neighbors=k)
    models["knn_k7_manhattan"] = KNeighborsClassifier(n_neighbors=7, p=1)
    models["dt_entropy"] = DecisionTreeClassifier(criterion="entropy", random_state=SEED)
    models["dt_gini"] = DecisionTreeClassifier(criterion="gini", random_state=SEED)
    models["dt_entropy_d4"] = DecisionTreeClassifier(criterion="entropy", max_depth=4, random_state=SEED)
    for n in (10, 20, 50, 100):
        models[f"rf_{n}"] = RandomForestClassifier(n_estimators=n, random_state=SEED)
    for lr in (0.1, 0.5):
        models[f"gb_lr{lr}"] = GradientBoostingClassifier(learning_rate=lr, max_depth=3, n_estimators=100,
                                                          random_state=SEED)
    return models


def model_comparison(X_train, y_train):
    rows = []
    for name, model in candidate_models().items():
        result = cross_validate(pipeline(model), X_train, y_train, cv=cv(), return_train_score=True,
                                scoring=["f1", "roc_auc", "accuracy"])
        auc_mean, auc_std = result["test_roc_auc"].mean(), result["test_roc_auc"].std(ddof=1)
        rows.append({"model": name,
                     "cv_f1_mean": result["test_f1"].mean(), "cv_f1_std": result["test_f1"].std(ddof=1),
                     "cv_auc_mean": auc_mean, "cv_auc_std": auc_std,
                     "cv_auc_low": auc_mean - 2 * auc_std, "cv_auc_high": auc_mean + 2 * auc_std,
                     "cv_accuracy_mean": result["test_accuracy"].mean(),
                     "train_accuracy_mean": result["train_accuracy"].mean(),
                     "fit_seconds_mean": result["fit_time"].mean()})
        print(f"  {name:18s} cv_auc={auc_mean:.3f} cv_f1={rows[-1]['cv_f1_mean']:.3f}")
    return pd.DataFrame(rows).round(4)


# --------------------------------------------------------------------------- Task 4
def imbalance_comparison(X_train, X_test, y_train, y_test):
    prep = make_pipeline(SimpleImputer(strategy="median"), StandardScaler()).fit(X_train)
    train_scaled, test_scaled = prep.transform(X_train), prep.transform(X_test)
    # SMOTE touches the scaled training rows only, never the test rows.
    smote_X, smote_y = SMOTE(random_state=SEED).fit_resample(train_scaled, y_train)
    fits = {"none": lr_model().fit(train_scaled, y_train),
            "class_weight_balanced": lr_model(class_weight="balanced").fit(train_scaled, y_train),
            "smote": lr_model().fit(smote_X, smote_y)}
    rows = []
    for strategy, model in fits.items():
        prob = model.predict_proba(test_scaled)[:, 1]
        rows.append({"strategy": strategy, **scores(y_test, (prob >= 0.5).astype(int), prob)})
    smote_counts = {"smote_train_rows": int(len(smote_y)), "smote_train_churners": int(np.sum(smote_y))}
    return pd.DataFrame(rows).round(4), smote_counts


# --------------------------------------------------------------------------- Task 5
def net_value(tp, fp, contact_cost=CONTACT_COST_INR):
    return tp * RETENTION_RATE * RETAINED_VALUE_INR - (tp + fp) * contact_cost


def threshold_table(y_test, prob):
    y_test = np.asarray(y_test)
    rows = []
    for t in THRESHOLDS:
        contact = prob >= t
        tp = int(np.sum(contact & (y_test == 1)))
        fp = int(np.sum(contact & (y_test == 0)))
        fn = int(np.sum(~contact & (y_test == 1)))
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * tp / (2 * tp + fp + fn) if tp else 0.0
        rows.append({"threshold": t, "tp": tp, "fp": fp, "fn": fn, "precision": round(precision, 4),
                     "recall": round(recall, 4), "f1": round(f1, 4), "net_value_inr": round(net_value(tp, fp), 2)})
    return pd.DataFrame(rows)


def choose_threshold(table):
    # idxmax returns the first maximum; the table is in ascending threshold order, so ties take the lower one.
    best = table.loc[table["net_value_inr"].idxmax()]
    f1_best = table.loc[table["f1"].idxmax()]
    return {"threshold": float(best["threshold"]), "net_value_inr": float(best["net_value_inr"]),
            "f1_optimal_threshold": float(f1_best["threshold"]),
            "net_value_at_f1_optimal_inr": float(f1_best["net_value_inr"])}


def doubled_cost_table(table):
    """Same 13 thresholds with the contact cost doubled (supports README answer D-4)."""
    out = table[["threshold", "tp", "fp"]].copy()
    out["net_value_inr_cost_500"] = table["net_value_inr"]
    out["net_value_inr_cost_1000"] = [round(net_value(tp, fp, 2 * CONTACT_COST_INR), 2)
                                      for tp, fp in zip(table["tp"], table["fp"])]
    return out


# --------------------------------------------------------------------------- Task 6
def risk_band(p, threshold):
    if p >= threshold:
        return "High"
    if p >= threshold / 2:
        return "Medium"
    return "Low"


def churn_scores(df, X, y, threshold):
    prob = cross_val_predict(pipeline(lr_model()), X, y, cv=cv(), method="predict_proba")[:, 1]
    out = pd.DataFrame({"subscriber_id": df["subscriber_id"], "churn_probability": np.round(prob, 4)})
    out["risk_band"] = [risk_band(p, threshold) for p in out["churn_probability"]]
    bands = ["High", "Medium", "Low"]
    summary = {"oof_roc_auc": round(roc_auc_score(y, prob), 4), "threshold": threshold,
               "rows_per_band": {b: int((out["risk_band"] == b).sum()) for b in bands},
               "churn_rate_per_band": {b: round(float(y[out["risk_band"] == b].mean()), 4) for b in bands}}
    return out, summary


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    df = load_features()
    y = df[TARGET].astype(int)
    X = encode(df)
    X_train, X_test, y_train, y_test = split(X, y)

    baseline = split_and_baseline(y_train, y_test)

    write_csv(leakage_scan(df), "leakage_scan.csv")
    write_csv(leakage_model_comparison(df, y), "leakage_model_comparison.csv")

    print("Cross-validating 16 models ...")
    write_csv(model_comparison(X_train, y_train), "model_comparison.csv")

    imbalance, smote_counts = imbalance_comparison(X_train, X_test, y_train, y_test)
    write_csv(imbalance, "imbalance_comparison.csv")
    baseline.update(smote_counts)
    write_json(baseline, "split_and_baseline.json")

    lr = pipeline(lr_model()).fit(X_train, y_train)
    table = threshold_table(y_test, lr.predict_proba(X_test)[:, 1])
    write_csv(table, "threshold_table.csv")
    choice = choose_threshold(table)
    write_json(choice, "chosen_threshold.json")
    write_csv(doubled_cost_table(table), "threshold_doubled_cost.csv")

    write_csv(pd.DataFrame({"feature": X.columns, "coefficient": np.round(lr[-1].coef_[0], 4)}),
              "lr_coefficients.csv")

    scored, summary = churn_scores(df, X, y, choice["threshold"])
    write_csv(scored, "churn_scores.csv")
    write_json(summary, "churn_scores_summary.json")

    for name in ["split_and_baseline.json", "leakage_scan.csv", "leakage_model_comparison.csv",
                 "imbalance_comparison.csv", "threshold_table.csv", "chosen_threshold.json",
                 "threshold_doubled_cost.csv", "lr_coefficients.csv", "churn_scores_summary.json"]:
        print(f"== {name}\n" + (OUTPUT_DIR / name).read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
