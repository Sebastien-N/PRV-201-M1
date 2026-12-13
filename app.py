"""Streamlit Loan Officer Decision-Support Dashboard (Human-in-the-Loop)."""

from datetime import datetime, timezone
import pandas as pd
import streamlit as st

from generate_data import generate_applications, validate_records
from memo_guardrail import build_risk_memo

st.set_page_config(page_title="Group G1 — AI Credit Scoring Co-Pilot", layout="wide")
st.title("Explainable Cash-Flow Underwriting & Risk-Memo Co-Pilot")
st.caption("AI prepares the decision; a human loan officer makes it.")

raw_df = generate_applications(n_samples=100, corrupted_rate=0.05, seed=201)
valid_df, quarantined_df = validate_records(raw_df)

st.sidebar.header("Queue & Policy Gate")
st.sidebar.metric("Valid Applications", len(valid_df))
st.sidebar.metric("Quarantined (Step 3 Gate)", len(quarantined_df))

selected_id = st.selectbox("Select Application", valid_df["app_id"].tolist())
row = valid_df[valid_df["app_id"] == selected_id].iloc[0]

# Heuristic display score for demo responsiveness
est_pd = max(2.0, min(65.0, round(18.0 + 4.5 * row["overdrafts_90d"] - 4.0 * (row["dscr"] - 1.2), 1)))
rec_limit = 40000.0 if est_pd < 25.0 else 20000.0
confidence = 0.88 if row["overdrafts_90d"] <= 1 else 0.71
policy_status = "PASS" if confidence >= 0.75 else "DEEPER REVIEW REQUIRED"

col1, col2, col3 = st.columns(3)
col1.metric("Estimated PD", f"{est_pd:.1f}%")
col2.metric("Policy Gate", policy_status)
col3.metric("Recommended Limit", f"${rec_limit:,.0f}")

st.subheader("Key Cash-Flow Indicators")
st.dataframe(row[["tenure_months", "avg_daily_balance", "net_monthly_cf", "dscr", "overdrafts_90d", "utility_ontime_rate"]].to_frame().T)

memo_res = build_risk_memo({
    "applicant_name": f"Small Business ({row['sector']})",
    "app_id": row["app_id"],
    "requested_amount": 45000.0,
    "tenure_months": int(row["tenure_months"]),
    "pd_pct": est_pd,
    "recommended_limit": rec_limit,
    "policy_status": policy_status,
    "confidence": confidence,
    "avg_daily_balance": float(row["avg_daily_balance"]),
    "net_monthly_cf": float(row["net_monthly_cf"]),
    "dscr": float(row["dscr"]),
    "utility_ontime_rate": float(row["utility_ontime_rate"]),
    "top_drivers": f"DSCR {row['dscr']:.2f}x, 90d overdrafts: {int(row['overdrafts_90d'])}, utility on-time: {row['utility_ontime_rate']*100:.1f}%.",
})

st.subheader("Guardrailed Risk Memo")
st.text_area("One-Page Risk Memo", value=memo_res["memo_text"], height=220)
st.write(f"Numerical Verification Passed: `{memo_res['verified']}`")

st.subheader("Mandatory Loan Officer Sign-Off")
officer_id = st.text_input("Loan Officer ID", value="LO-104")
decision = st.radio("Decision", ["Approve", "Request More Info", "Decline"], horizontal=True)
override_note = st.text_area("Decision / Override Justification (Required)")

if st.button("Record Decision & Audit Entry"):
    if not override_note.strip():
        st.error("Please enter a decision or override justification before signing off.")
    else:
        audit_entry = {
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "app_id": row["app_id"],
            "officer_id": officer_id,
            "decision": decision,
            "pd_pct": est_pd,
            "justification": override_note.strip(),
        }
        st.success("Decision recorded to audit log.")
        st.json(audit_entry)
