"""Deterministic & payload-grounded risk memo builder with numerical verification."""

import re


def build_risk_memo(payload: dict) -> dict:
    memo_text = (
        f"APPLICANT: {payload['applicant_name']} (ID: {payload['app_id']})\n"
        f"REQUESTED FACILITY: ${payload['requested_amount']:,.0f} | TENURE: {payload['tenure_months']} months\n"
        f"MODEL DEFAULT PROBABILITY: {payload['pd_pct']:.1f}% | RECOMMENDED LIMIT: ${payload['recommended_limit']:,.0f}\n"
        f"POLICY GATE: {payload['policy_status']} (Confidence: {payload['confidence']:.2f})\n\n"
        f"Cash-Flow Summary: 90-day average daily balance is ${payload['avg_daily_balance']:,.0f}, "
        f"net monthly cash flow is ${payload['net_monthly_cf']:,.0f}, DSCR is {payload['dscr']:.2f}x, "
        f"and recurring utility on-time payment rate is {payload['utility_ontime_rate']*100:.1f}%.\n"
        f"Top Risk / Quality Drivers: {payload['top_drivers']}\n"
        f"Officer Action: Review verified cash-flow metrics and record final approval, counter-offer, or decline."
    )

    allowed_numbers = {
        round(float(payload["requested_amount"]), 1),
        round(float(payload["tenure_months"]), 1),
        round(float(payload["pd_pct"]), 1),
        round(float(payload["recommended_limit"]), 1),
        round(float(payload["confidence"]), 2),
        round(float(payload["avg_daily_balance"]), 1),
        round(float(payload["net_monthly_cf"]), 1),
        round(float(payload["dscr"]), 2),
        round(float(payload["utility_ontime_rate"] * 100), 1),
    }

    extracted = [float(x.replace(",", "")) for x in re.findall(r"\b\d+(?:,\d{3})*(?:\.\d+)?\b", memo_text)]
    unverified_nums = [
        num for num in extracted
        if not any(abs(num - allowed) <= 0.15 for allowed in allowed_numbers)
    ]

    return {
        "memo_text": memo_text,
        "verified": len(unverified_nums) == 0,
        "unverified_numbers": unverified_nums,
    }


if __name__ == "__main__":
    sample = {
        "applicant_name": "Harborview Bakery & Cafe LLC",
        "app_id": "SB-2026-0418",
        "requested_amount": 45000,
        "tenure_months": 14,
        "pd_pct": 14.2,
        "recommended_limit": 40000,
        "policy_status": "PASS",
        "confidence": 0.91,
        "avg_daily_balance": 18450,
        "net_monthly_cf": 4890,
        "dscr": 1.68,
        "utility_ontime_rate": 1.00,
        "top_drivers": "14-month tenure (+3.1% PD), inflow volatility CV=0.34 (+1.8% PD), 0 overdrafts (-6.4% PD).",
    }
    res = build_risk_memo(sample)
    print("Verified:", res["verified"])
    print(res["memo_text"])
