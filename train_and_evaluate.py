"""Train baseline Logistic Regression and LightGBM models and check fairness."""

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, brier_score_loss, recall_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
import lightgbm as lgb

from generate_data import generate_applications, validate_records

FEATURE_COLS = [
    "tenure_months", "avg_daily_balance", "min_balance_30d", "cash_buffer_days",
    "net_monthly_cf", "dscr", "inflow_cv", "overdrafts_90d", "nsf_90d",
    "ar_past_due_30d_pct", "top_customer_pct", "utility_ontime_rate",
]


def run_evaluation():
    raw_df = generate_applications(n_samples=3000, corrupted_rate=0.05, seed=201)
    valid_df, quarantined_df = validate_records(raw_df)
    print(f"Data Validation Gate caught {len(quarantined_df)} / {len(raw_df) - len(valid_df)} corrupted rows.")

    X = valid_df[FEATURE_COLS]
    y = valid_df["default_label"]

    X_train, X_test, y_train, y_test, meta_train, meta_test = train_test_split(
        X, y, valid_df[["is_startup", "is_rural", "sector"]],
        test_size=0.25, stratify=y, random_state=201
    )

    lr_model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000, random_state=201))
    lr_model.fit(X_train, y_train)
    lr_probs = lr_model.predict_proba(X_test)[:, 1]

    lgbm_model = lgb.LGBMClassifier(
        n_estimators=180,
        learning_rate=0.05,
        num_leaves=23,
        random_state=201,
        verbose=-1,
    )
    lgbm_model.fit(X_train, y_train)
    lgbm_probs = lgbm_model.predict_proba(X_test)[:, 1]
    lgbm_preds = (lgbm_probs >= 0.50).astype(int)

    print("\n--- Test Set Performance (LightGBM) ---")
    print(f"ROC-AUC:         {roc_auc_score(y_test, lgbm_probs):.3f} (LR baseline: {roc_auc_score(y_test, lr_probs):.3f})")
    print(f"Accuracy:        {accuracy_score(y_test, lgbm_preds):.3f}")
    print(f"Default Recall:  {recall_score(y_test, lgbm_preds):.3f}")
    print(f"Brier Score:     {brier_score_loss(y_test, lgbm_probs):.3f}")

    # Approval parity at PD < 0.22 (Four-Fifths check)
    approved = lgbm_probs < 0.22
    startup_rate = approved[meta_test["is_startup"] == 1].mean()
    established_rate = approved[meta_test["is_startup"] == 0].mean()
    air_startup = startup_rate / established_rate if established_rate > 0 else 0.0
    print(f"Startup Approval Rate: {startup_rate:.3f} vs Established: {established_rate:.3f} | AIR = {air_startup:.2f}")


if __name__ == "__main__":
    run_evaluation()
