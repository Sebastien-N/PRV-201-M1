"""Deterministic dataset & data-quality gate test generator for Group G1."""

import numpy as np
import pandas as pd


def generate_applications(n_samples: int = 2500, corrupted_rate: float = 0.05, seed: int = 201) -> pd.DataFrame:
    rng = np.random.default_rng(seed)

    tenure_months = rng.integers(6, 144, size=n_samples)
    avg_daily_balance = np.exp(rng.normal(loc=9.6, scale=0.75, size=n_samples))
    min_balance_30d = avg_daily_balance * rng.uniform(0.15, 0.75, size=n_samples)
    cash_buffer_days = np.clip(rng.normal(loc=28, scale=14, size=n_samples), 2, 120)
    net_monthly_cf = rng.normal(loc=5200, scale=3400, size=n_samples)
    dscr = np.clip((net_monthly_cf / 2600.0) + rng.normal(0, 0.25, size=n_samples), 0.3, 4.5)
    inflow_cv = np.clip(rng.normal(loc=0.28, scale=0.12, size=n_samples), 0.05, 0.95)
    overdrafts_90d = rng.poisson(lam=0.8, size=n_samples)
    nsf_90d = rng.poisson(lam=0.35, size=n_samples)
    ar_past_due_30d_pct = np.clip(rng.beta(a=2.0, b=9.0, size=n_samples) * 100, 0, 85)
    top_customer_pct = np.clip(rng.beta(a=2.2, b=5.5, size=n_samples) * 100, 5, 90)
    utility_ontime_rate = np.clip(rng.beta(a=14.0, b=1.8, size=n_samples), 0.4, 1.0)

    is_startup = (tenure_months < 24).astype(int)
    is_rural = rng.binomial(1, 0.32, size=n_samples)
    sector = rng.choice(["Retail / Food Service", "Professional Services", "Light Manufacturing", "Healthcare / Wellness"], size=n_samples)

    # Underlying default propensity
    logit = (
        -1.35
        - 0.006 * np.minimum(tenure_months, 60)
        - 0.035 * cash_buffer_days
        - 0.55 * dscr
        + 1.35 * inflow_cv
        + 0.24 * overdrafts_90d
        + 0.30 * nsf_90d
        + 0.015 * ar_past_due_30d_pct
        + 0.008 * top_customer_pct
        - 1.80 * (utility_ontime_rate - 0.85)
        + rng.normal(0, 0.45, size=n_samples)
    )
    default_prob_true = 1.0 / (1.0 + np.exp(-logit))
    default_label = rng.binomial(1, np.clip(default_prob_true, 0.02, 0.85))

    df = pd.DataFrame({
        "app_id": [f"SB-2026-{1000 + i}" for i in range(n_samples)],
        "tenure_months": tenure_months,
        "avg_daily_balance": np.round(avg_daily_balance, 2),
        "min_balance_30d": np.round(min_balance_30d, 2),
        "cash_buffer_days": np.round(cash_buffer_days, 1),
        "net_monthly_cf": np.round(net_monthly_cf, 2),
        "dscr": np.round(dscr, 2),
        "inflow_cv": np.round(inflow_cv, 3),
        "overdrafts_90d": overdrafts_90d,
        "nsf_90d": nsf_90d,
        "ar_past_due_30d_pct": np.round(ar_past_due_30d_pct, 1),
        "top_customer_pct": np.round(top_customer_pct, 1),
        "utility_ontime_rate": np.round(utility_ontime_rate, 3),
        "is_startup": is_startup,
        "is_rural": is_rural,
        "sector": sector,
        "default_label": default_label,
    })

    # Inject corrupted/incomplete records for Step 3 validation testing
    n_corrupt = int(n_samples * corrupted_rate)
    corrupt_idx = rng.choice(n_samples, size=n_corrupt, replace=False)
    df.loc[corrupt_idx[: n_corrupt // 2], "avg_daily_balance"] = np.nan
    df.loc[corrupt_idx[n_corrupt // 2 :], "dscr"] = -1.0
    return df


def validate_records(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Step 3 gate: separates valid records from malformed/incomplete records."""
    required_cols = [
        "tenure_months", "avg_daily_balance", "min_balance_30d", "cash_buffer_days",
        "net_monthly_cf", "dscr", "inflow_cv", "overdrafts_90d", "nsf_90d",
        "ar_past_due_30d_pct", "top_customer_pct", "utility_ontime_rate",
    ]
    valid_mask = (
        df[required_cols].notna().all(axis=1)
        & (df["avg_daily_balance"] > 0)
        & (df["dscr"] >= 0)
        & (df["tenure_months"] > 0)
    )
    return df[valid_mask].copy(), df[~valid_mask].copy()


if __name__ == "__main__":
    data = generate_applications()
    valid_df, quarantined_df = validate_records(data)
    data.to_csv("applications_raw.csv", index=False)
    valid_df.to_csv("applications_valid.csv", index=False)
    quarantined_df.to_csv("applications_quarantined.csv", index=False)
    print(f"Generated {len(data)} records | Valid: {len(valid_df)} | Quarantined: {len(quarantined_df)}")
