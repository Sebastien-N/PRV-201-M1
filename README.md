# Explainable Cash-Flow Underwriting & AI Risk-Memo Assistant (PRV 201 — Group G1)

**Track:** Track D — Apply (Finance / Small Business Lending)  
**Team:** Sebastien Nappi, Jayden Guan, Bradley Barrera, Oscar Umana Garcia, Ian Choi

## Overview
Decision-support prototype for small-business term loans and lines of credit ($10,000–$150,000) at community and regional banks. The system pairs a calibrated gradient-boosted credit-risk model (LightGBM) with deterministic feature attributions, data-quality gating, a payload-locked risk memo generator, and a Streamlit review workspace where a human loan officer retains final decision authority.

## Repository Structure
- `generate_data.py` — Generates synthetic small-business cash-flow, invoice, and utility-payment records paired with historical loan outcomes, including corrupted/incomplete test cases to exercise the Step 3 data-validation gate.
- `train_and_evaluate.py` — Trains a Logistic Regression baseline and a LightGBM model, computes ROC-AUC, accuracy, recall, false-positive rate, Brier score, and subgroup approval parity (Four-Fifths Rule).
- `memo_guardrail.py` — Builds a structured risk-memo draft strictly from verified feature/score inputs and runs a post-generation numerical consistency check.
- `app.py` — Interactive Streamlit loan-officer queue and single-application decision workspace with mandatory human sign-off and audit logging.
- `docs/M5_Capstone_Case_Study.md` — Final M5 Capstone Case Study and presentation guide.

## Quickstart
```bash
pip install -r requirements.txt
python generate_data.py
python train_and_evaluate.py
streamlit run app.py
```
