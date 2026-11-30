"""
CKD screening prototype (NHANES 2021-2023)
==========================================
Proof of concept: risk-based SCREENING for undiagnosed CKD using
variables a PHC / ASHA worker can collect. Not a deterioration predictor,
not for clinical use.

Run:  python ckd_screening_pipeline.py --data CKD_NHANES_2021_2023.csv
Needs: pandas numpy scikit-learn matplotlib joblib
"""
import argparse
import os
import warnings

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.calibration import calibration_curve
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, roc_auc_score, roc_curve
from sklearn.model_selection import (RepeatedStratifiedKFold, cross_val_predict,
                                     cross_val_score, train_test_split)
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")
SEED = 42
rng = np.random.default_rng(SEED)

# ----------------------------------------------------------------------
# 1. LOAD + REBUILD THE LABEL (KDIGO: eGFR < 60 OR ACR >= 30 mg/g)
# ----------------------------------------------------------------------
def load_and_label(path):
    df = pd.read_csv(path)
    n0 = len(df)
    # adults with both measurements needed to define CKD
    df = df[(df["age"] >= 18) & df["egfr"].notna() & df["albumin_creatinine_ratio"].notna()].copy()
    df["ckd"] = ((df["egfr"] < 60) | (df["albumin_creatinine_ratio"] >= 30)).astype(int)
    print(f"Rows in file: {n0} | adults with eGFR and ACR: {len(df)}")
    print(f"CKD cases (KDIGO): {df['ckd'].sum()} ({df['ckd'].mean():.1%})")
    print("NOTE: original 'ckd_present' column is NOT used (labels all 'Unknown' rows as CKD).\n")
    return df


# ----------------------------------------------------------------------
# 2. CLEAN + ENCODE
# ----------------------------------------------------------------------
def clean(df):
    df["male"] = (df["gender"] == "Male").astype(int)
    for col in ["diabetes_diagnosed", "ever_smoked"]:
        s = df[col].replace({7: np.nan, 9: np.nan})   # refused / don't know -> missing
        df[col] = (s == 1).astype(float).where(s.notna())  # 1=yes ; 2/3 -> 0
    df["hypertensive_bp"] = ((df["bp_systolic"] >= 140) | (df["bp_diastolic"] >= 90)).astype(float)
    df.loc[df[["bp_systolic", "bp_diastolic"]].isna().any(axis=1), "hypertensive_bp"] = np.nan
    return df


# Feature sets. Leaky columns (egfr, creatinine, ACR, urine albumin/creatinine,
# ckd_stage, ckd_present) are deliberately excluded.
PHC = ["age", "male", "bmi", "bp_systolic", "bp_diastolic", "diabetes_diagnosed", "ever_smoked"]
LABS = PHC + ["blood_urea_nitrogen", "albumin_serum", "uric_acid",
              "phosphorus", "bicarbonate", "calcium"]


# ----------------------------------------------------------------------
# 3. RULE-BASED SCORE (transparent baseline: "do we even need ML?")
# ----------------------------------------------------------------------
def rule_score(d):
    s = np.zeros(len(d))
    s += np.select([d["age"] >= 60, d["age"] >= 45], [2, 1], default=0)
    s += 2 * d["diabetes_diagnosed"].fillna(0)
    s += 1 * d["hypertensive_bp"].fillna(0)
    s += 1 * (d["bmi"].fillna(0) >= 30)
    s += 1 * d["ever_smoked"].fillna(0)
    return s  # range 0-7


# ----------------------------------------------------------------------
# helpers
# ----------------------------------------------------------------------
def lr_model():
    # no class_weight: keeps probabilities calibrated; threshold is chosen separately
    return make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                         LogisticRegression(max_iter=2000))


def gb_model():
    return make_pipeline(SimpleImputer(strategy="median"),
                         HistGradientBoostingClassifier(max_depth=3, learning_rate=0.05,
                                                        max_iter=200, random_state=SEED))


def boot_auc(y, p, n=1000):
    y, p = np.asarray(y), np.asarray(p)
    vals = []
    for _ in range(n):
        i = rng.integers(0, len(y), len(y))
        if y[i].min() != y[i].max():
            vals.append(roc_auc_score(y[i], p[i]))
    return roc_auc_score(y, p), np.percentile(vals, 2.5), np.percentile(vals, 97.5)


def sens_spec_ppv(y, flag):
    y, flag = np.asarray(y), np.asarray(flag)
    tp = ((flag == 1) & (y == 1)).sum(); fn = ((flag == 0) & (y == 1)).sum()
    tn = ((flag == 0) & (y == 0)).sum(); fp = ((flag == 1) & (y == 0)).sum()
    return tp / (tp + fn), tn / (tn + fp), (tp / (tp + fp) if tp + fp else np.nan)


def threshold_for_sensitivity(y, p, target):
    """Highest threshold that still reaches the target sensitivity (on training data)."""
    fpr, tpr, thr = roc_curve(y, p)
    ok = np.where(tpr >= target)[0][0]
    return thr[ok]


# ----------------------------------------------------------------------
# MAIN
# ----------------------------------------------------------------------
def main(path, out):
    os.makedirs(out, exist_ok=True)
    df = clean(load_and_label(path))
    y = df["ckd"]

    # 4. SPLIT: lock the test set; do not touch until the end
    tr, te = train_test_split(df, test_size=0.2, stratify=y, random_state=SEED)
    ytr, yte = tr["ckd"], te["ckd"]
    print(f"Train {len(tr)} | Test {len(te)} | CKD prevalence train {ytr.mean():.1%}, test {yte.mean():.1%}\n")

    # 5. CROSS-VALIDATION on TRAIN ONLY (5-fold x 3)
    cv = RepeatedStratifiedKFold(n_splits=5, n_repeats=3, random_state=SEED)
    candidates = {
        "LR  (PHC variables)": (lr_model(), PHC),
        "GB  (PHC variables)": (gb_model(), PHC),
        "LR  (PHC + labs)": (lr_model(), LABS),
        "GB  (PHC + labs)": (gb_model(), LABS),
    }
    print("=== Cross-validated AUROC (train set) ===")
    cv_res = {}
    for name, (m, feats) in candidates.items():
        sc = cross_val_score(m, tr[feats], ytr, cv=cv, scoring="roc_auc")
        cv_res[name] = sc.mean()
        print(f"{name:22s} {sc.mean():.3f} +/- {sc.std():.3f}")
    print(f"{'Rule score (no ML)':22s} {roc_auc_score(ytr, rule_score(tr)):.3f}  (no fitting needed)\n")

    # 6. FINAL MODELS fitted on train, evaluated ONCE on test
    final = {}
    for name, (m, feats) in candidates.items():
        m.fit(tr[feats], ytr)
        final[name] = (m, feats, m.predict_proba(te[feats])[:, 1])
    final["Rule score (no ML)"] = (None, None, rule_score(te))

    print("=== Held-out TEST set: AUROC (95% bootstrap CI) and Brier score ===")
    for name, (m, feats, p) in final.items():
        a, lo, hi = boot_auc(yte, p)
        brier = (f"{brier_score_loss(yte, p):.3f}" if m is not None else "n/a")
        print(f"{name:22s} AUROC {a:.3f} ({lo:.3f}-{hi:.3f}) | Brier {brier}")
    print()

    # 7. CHOOSE THE MAIN MODEL = logistic regression, PHC variables (interpretable, deployable)
    main_name = "LR  (PHC variables)"
    model, feats, p_te = final[main_name]

    # thresholds picked from out-of-fold predictions on TRAIN (test stays untouched)
    oof = cross_val_predict(lr_model(), tr[PHC], ytr, cv=5, method="predict_proba")[:, 1]
    t_low = threshold_for_sensitivity(ytr, oof, 0.90)    # below this = low risk
    t_high = threshold_for_sensitivity(ytr, oof, 0.50)   # at/above this = high risk
    print("=== Risk tiers (main model) ===")
    print(f"Moderate starts at risk >= {t_low:.3f} (targets 90% sensitivity)")
    print(f"High starts at risk >= {t_high:.3f} (targets about 50% sensitivity)")
    tier = np.where(p_te >= t_high, "High", np.where(p_te >= t_low, "Moderate", "Low"))
    tab = pd.DataFrame({"tier": tier, "ckd": yte.values}).groupby("tier")["ckd"].agg(["count", "mean"])
    tab = tab.reindex(["Low", "Moderate", "High"]).rename(columns={"count": "n", "mean": "CKD rate"})
    print(tab.round(3).to_string())
    flag = (p_te >= t_low).astype(int)
    se, sp, ppv = sens_spec_ppv(yte, flag)
    print(f"\nScreen-positive = Moderate or High: sensitivity {se:.2f}, specificity {sp:.2f}, "
          f"PPV {ppv:.2f}, share of people referred for confirmatory test {flag.mean():.0%}\n")
    print("Rule: score >= 3 as screen-positive (for comparison)")
    se2, sp2, ppv2 = sens_spec_ppv(yte, (rule_score(te) >= 3).astype(int))
    print(f"      sensitivity {se2:.2f}, specificity {sp2:.2f}, PPV {ppv2:.2f}\n")

    # 8. EXPLAINABILITY: odds ratios per 1 SD (logistic regression)
    lr = model.named_steps["logisticregression"]
    orr = pd.Series(np.exp(lr.coef_[0]), index=PHC).sort_values(ascending=False)
    print("=== Odds ratios per 1-SD increase (main model) ===")
    print(orr.round(2).to_string(), "\n")

    # 9. FAIRNESS CHECK: AUROC by subgroup on test set
    print("=== Subgroup AUROC (test set) ===")
    sub = te.assign(p=p_te)
    for col in ["gender", "ethnicity"]:
        for g, d in sub.groupby(col):
            if d["ckd"].nunique() == 2 and len(d) >= 40:
                print(f"{col:9s} {g:24s} n={len(d):4d}  AUROC {roc_auc_score(d['ckd'], d['p']):.3f}")
    print()

    # 10. PLOTS
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.5))
    for name, (m, f, p) in final.items():
        fpr, tpr, _ = roc_curve(yte, p)
        ax[0].plot(fpr, tpr, label=f"{name} ({roc_auc_score(yte, p):.2f})")
    ax[0].plot([0, 1], [0, 1], "k--", lw=0.8)
    ax[0].set(xlabel="1 - Specificity", ylabel="Sensitivity", title="ROC (test set)")
    ax[0].legend(fontsize=7)
    frac, mean_p = calibration_curve(yte, p_te, n_bins=8, strategy="quantile")
    ax[1].plot(mean_p, frac, "o-", label="Main model")
    ax[1].plot([0, 0.6], [0, 0.6], "k--", lw=0.8)
    ax[1].set(xlabel="Predicted risk", ylabel="Observed CKD rate", title="Calibration (test set)")
    ax[1].legend()
    plt.tight_layout()
    plt.savefig(os.path.join(out, "roc_calibration.png"), dpi=150)

    # 11. SAVE MODEL + a risk function for the demo app
    joblib.dump({"model": model, "features": PHC, "t_low": t_low, "t_high": t_high},
                os.path.join(out, "ckd_phc_model.joblib"))
    print(f"Saved plots and model to ./{out}/")
    print("DISCLAIMER: screening prototype trained on US NHANES data; needs validation "
          "on Indian data. Not for clinical use.")


def predict_risk(bundle_path, age, male, bmi, sbp, dbp, diabetes, ever_smoked):
    """Use inside Streamlit: returns (risk, tier)."""
    b = joblib.load(bundle_path)
    x = pd.DataFrame([[age, male, bmi, sbp, dbp, diabetes, ever_smoked]], columns=b["features"])
    r = b["model"].predict_proba(x)[0, 1]
    tier = "High" if r >= b["t_high"] else "Moderate" if r >= b["t_low"] else "Low"
    return r, tier


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="CKD_NHANES_2021_2023.csv")
    ap.add_argument("--out", default="ckd_outputs")
    a = ap.parse_args()
    main(a.data, a.out)
