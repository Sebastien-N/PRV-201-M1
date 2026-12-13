# PRV 201 M5 — Final Capstone Case Study (Group G1)

**Project:** Explainable Cash-Flow Underwriting & AI Risk-Memo Assistant for Community and Regional Banks  
**Track:** Track D — Apply (Finance)  
**Team:** Sebastien Nappi, Jayden Guan, Bradley Barrera, Oscar Umana Garcia, Ian Choi

## 1. Problem & Opportunity
Small businesses and startups frequently face slow, high-cost underwriting and thin-file rejections at regional and community banks because fixed manual review overhead (~4.5 hours and ~$315 per application in our benchmark model) does not scale down for smaller loans ($10,000–$150,000), while legacy tenure rules penalize younger businesses with healthy cash flow.

## 2. Solution & Guardrails
- **Data & Validation Gate:** Combines historical SBA 7(a) loan outcomes with cash-flow, invoice, and utility-payment signals; Step 3 validation filters missing/corrupted records before scoring.
- **Explainable Scoring & Memo Generation:** A gradient-boosted model estimates default risk with feature-level explanations, while a payload-grounded memo template drafts a concise underwriting summary verified against source numbers.
- **Human-in-the-Loop Dashboard:** Routes low-confidence or high-concentration files to deeper review and requires a loan officer's recorded sign-off and reason before any final action.

## 3. Summary Impact & Rollout
- **Efficiency & Economics:** Reduces estimated underwriting time by ~42% and cost per application by ~33%, projecting +$297,080 net Year-1 value on a 2,400-application regional bank benchmark with ~4-month payback.
- **Fairness & Governance:** Improves startup approval parity from 0.54 to 0.86 while keeping final credit decisions under human control.
- **Adoption Path:** Run in shadow mode on consented cash-flow feeds, execute a controlled small-dollar pilot, and integrate into the Loan Origination System (LOS) with ongoing drift and fairness monitoring.
