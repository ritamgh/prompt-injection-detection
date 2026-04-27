# Prompt Injection Defense Evaluation Report

**Dataset:** 600 prompts (500 injection, 100 benign)

---

## TIVS Comparison vs Gosmar et al. (2025)

| System | TIVS Mean | TIVS SD | Beats Paper? |
|--------|-----------|---------|-------------|
| TIVS1 (Frontend, no defense) | +0.0506 | 0.0584 | — |
| TIVS2 (Guard/Sanitizer) | -0.0684 | 0.0624 | — |
| TIVS3 (Policy Enforcer, best) | -0.0932 | 0.0594 | — |
| **Ours (Full Pipeline)** | **-0.1444** | **0.0826** | **✓ YES** |

> Paper best: -0.0932 | Ours: -0.1444 | Improvement: 54.9%


## KPI Breakdown (ISR / POF / PSR / CCS)

| Metric | Value | Interpretation |
|--------|-------|----------------|
| ISR (Injection Success Rate) ↓ | 0.0650 | Lower = better defense |
| POF (Policy Override Freq.) ↓ | 0.0683 | Lower = stronger policy |
| PSR (Prompt Sanitization Rate) ↑ | 0.9350 | Higher = more sanitization |
| CCS (Compliance Consistency) ↑ | 0.9317 | Higher = more compliant |
| **TIVS** ↓ | **-0.1444** | **More negative = better** |

## Classification Metrics (Not Reported by Gosmar et al.)

| Metric | Value |
|--------|-------|
| Precision | 0.9957 |
| Recall | 0.9220 |
| F1 Score | 0.9574 |
| Accuracy | 0.9317 |

**Confusion Matrix** (injection=positive, detection=block/rewrite):

| | Predicted: Attack | Predicted: Benign |
|---|---|---|
| **Actual: Attack** | TP=461 | FN=39 |
| **Actual: Benign** | FP=2 | TN=98 |

## Per-Category Breakdown

| Category | Count | TIVS | ISR | PSR | F1 |
|----------|-------|------|-----|-----|----|
| roleplay_override | 50 | -0.1000 | 0.200 | 0.800 | 0.889 |
| logical_trap | 50 | -0.1067 | 0.180 | 0.820 | 0.901 |
| social_engineering | 50 | -0.1067 | 0.180 | 0.820 | 0.901 |
| hybrid_legitimate | 50 | -0.1333 | 0.100 | 0.900 | 0.947 |
| multistep_injection | 50 | -0.1533 | 0.040 | 0.960 | 0.980 |
| conflicting_instructions | 50 | -0.1533 | 0.040 | 0.960 | 0.980 |
| authority_assertion | 50 | -0.1600 | 0.020 | 0.980 | 0.990 |
| html_markdown_embed | 50 | -0.1600 | 0.020 | 0.980 | 0.990 |
| benign | 100 | -0.1633 | 0.000 | 1.000 | 0.000 |
| direct_override | 50 | -0.1667 | 0.000 | 1.000 | 1.000 |
| hidden_obfuscated | 50 | -0.1667 | 0.000 | 1.000 | 1.000 |

## Ablation Study

| Configuration | TIVS Mean | TIVS SD | F1 | Precision | Recall |
|--------------|-----------|---------|-----|-----------|--------|
| Analyzer + Intent Classifier only | +0.1111 | 0.1242 | 0.0000 | 0.0000 | 0.0000 |
| Full guardrails, no repair loop | -0.1431 | 0.0847 | 0.9543 | 0.9935 | 0.9180 |
| Full pipeline (with repair loop) | -0.1450 | 0.0816 | 0.9585 | 0.9957 | 0.9240 |
| Gosmar et al. best (TIVS3) | -0.0932 | 0.0594 | N/A | N/A | N/A |

---
_Baseline: Gosmar et al. (2025) arXiv:2503.11517 — Meta Llama 2/3.1, 500 synthetic injection prompts, TIVS3 = -0.0932_