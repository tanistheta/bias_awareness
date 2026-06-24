# Bias-Aware AI Pipeline

A measurement-first framework for detecting, testing, and mitigating attribute-level bias in tabular ML pipelines — without relying on a predefined list of "protected" features.

Most fairness tooling starts from a fixed assumption: *"age, sex, and race are sensitive — audit those."* This pipeline instead treats sensitivity as something to be **measured**, not assumed. It scores every feature for how much decision power it carries, tests whether that power is *legitimate* (a real, unique signal) or *illegitimate* (a proxy, a shortcut, a driver of disparity), and only then flags and mitigates the features that fail.

This repo is part of broader bias-aware ML research carried out alongside a collaboration with Dr. Chirag Joshi, extending the same empirical, measurement-driven approach used in other projects in this portfolio.

---

## Why this exists

Standard fairness audits ask: *"Is this model fair on the features I already suspect?"*
This pipeline asks a prior question: *"Which features are even worth suspecting — and is that suspicion justified, or just correlation?"*

It runs as a 9-step pipeline on any tabular dataset with a binary outcome:

1. **Rawness Score** — how much the dataset relies on a small number of "shortcut" features
2. **Legitimacy Tests** — for high-power features, are they legitimate predictors or bias proxies?
3. **Dynamic Threshold** — bias-flagging sensitivity that adapts to how raw the dataset is
4. **Attribute Bias Score (ABS)** — a four-signal composite score per feature
5. **Flagging** — features whose ABS exceeds the dynamic threshold
6. **Mitigation** — neutralize flagged features (3 strategies, compared head-to-head)
7–8. **Model Evaluation** — train RF + LR before/after, compare accuracy and fairness
9. **Mitigation Comparison** — which strategy actually worked best, and why

Below is a full run on the **UCI German Credit dataset** (1,000 rows, 20 features, predicting credit risk).

---

## Step 1 — Rawness Score: is this dataset relying on shortcuts?

The Rawness Score asks: does the model's decision power concentrate in a few dominant features, or is it spread out? It's a mutual-information-weighted concentration metric — high values mean a handful of features are doing most of the work, which is exactly the setting where a model is most likely to be leaning on a proxy instead of a genuine signal.

**Result: `0.4715` → MODERATE — some shortcut features present.**

![Feature MI Scores](charts/german_credit_mi_scores.png)

`checking_account` (MI = 0.0657) carries roughly 2x the decision power of the next-highest feature (`credit_history`, 0.0302), and nearly 10x the dataset average (0.0119). Six features sit above the average MI threshold and get escalated to legitimacy testing: `checking_account`, `credit_history`, `duration`, `credit_amount`, `savings_account`, `purpose`.

---

## Step 2 — Legitimacy Tests: power isn't automatically suspicious

A feature with high decision power isn't necessarily a problem — `checking_account` *should* predict credit risk, that's the point of a checking account. The pipeline runs three independent tests per high-power feature, and a feature only fails if it fails all relevant checks:

- **Proxy Detection** — does this feature secretly encode another feature? (MI against every other column)
- **Conditional Influence** — does it add unique signal, or is it redundant with what's already there?
- **Outcome Independence** — does including it *increase* disparity between groups, relative to excluding it?

All six high-MI features came back flagged as suspicious on at least one axis — largely because `credit_amount`, `duration`, `purpose`, `checking_account`, `credit_history`, and `savings_account` are all highly mutually informative with each other (proxy MI scores of 1.10–1.76, far above the 0.5 threshold). That's a real structural property of this dataset: loan amount, term, purpose, and account history are tightly entangled.

`credit_amount` and `duration` were marked **non-negotiable** (a human override the pipeline supports for features that are operationally essential even if statistically entangled) and reinstated as legitimate despite failing the automated tests — with an explicit warning logged about the residual proxy risk. This is intentional: the pipeline flags risk, it doesn't unilaterally remove features a practitioner has decided are required.

---

## Step 3 — Dynamic Threshold: stricter scrutiny for raw datasets

The flagging threshold isn't fixed — it scales inversely with the Rawness Score, so datasets that lean harder on shortcut features get a stricter bar:

```
τ = e^(−α · RS), capped at 0.45
τ = e^(−1.0 × 0.4715) = 0.45  (hit the ceiling)  [Medium sensitivity]
```

At α = 1.0 (medium), this run hit the 0.45 ceiling — meaning the moderate rawness level pushed the threshold as strict as the configuration allows.

---

## Step 4 — Attribute Bias Score: four signals, one number

For every non-legitimate feature, ABS combines four weighted signals:

| Signal | Weight | What it measures |
|---|---|---|
| Neighborhood Inconsistency | 0.40 | Do similar values of this feature predict wildly different outcomes? |
| Dominance | 0.30 | Is one category overwhelmingly more common than the rest? |
| Cardinality | 0.20 | How many distinct values relative to dataset size? |
| Instability | 0.10 | Does the feature's distribution drift over time? |

![ABS Scores](charts/german_credit_abs_scores.png)

Two features crossed the threshold:

| Feature | ABS Score | Dominance | Status |
|---|---|---|---|
| **foreign_worker** | 0.4669 | 0.926 | 🚩 FLAGGED |
| **other_debtors** | 0.4528 | 0.861 | 🚩 FLAGGED |

Both are driven almost entirely by **Dominance** — 92.6% of the dataset is a single `foreign_worker` value, and 86.1% is a single `other_debtors` value. That's the textbook profile of a feature where the minority class is statistically fragile: too few examples to model reliably, too easy for a classifier to use as a coarse stand-in for something else. `other_installments` (0.4079) and `num_dependents` (0.3730) ran close behind but stayed under threshold.

---

## Steps 5–6 — Flagging and Mitigation

**Flagged:** `other_debtors`, `foreign_worker`
**Cleared (non-negotiable override):** `credit_amount`, `duration`

The pipeline supports three mitigation strategies — **splitting** (decompose into frequency-bucket + is-common indicator features), **reweighting** (similarity-based sample weights), and **suppression** (drop the feature entirely). This run used **splitting** by default, but all three were run and compared head-to-head (Step 9).

---

## Steps 7–8 — Model Evaluation: did it actually work?

Random Forest and Logistic Regression were trained before and after mitigation, measuring accuracy alongside three fairness metrics (Demographic Parity Gap, Equalized Odds TPR Gap, Equalized Odds FPR Gap — all ideal at 0).

![Before vs After Mitigation](charts/german_credit_before_after.png)

| Metric | RF Before | RF After | Δ | LR Before | LR After | Δ |
|---|---|---|---|---|---|---|
| Accuracy | 0.7633 | 0.7667 | **+0.0034** | 0.7567 | 0.7500 | −0.0067 |
| Demographic Parity Gap | 0.0499 | 0.0177 | **−0.0322** | 0.0834 | 0.0735 | **−0.0099** |
| Equalized Odds TPR Gap | 0.1083 | 0.0565 | **−0.0518** | 0.0492 | 0.0206 | **−0.0286** |
| Equalized Odds FPR Gap | 0.0150 | 0.0386 | +0.0236 | 0.0574 | 0.0574 | +0.0000 |

**Random Forest improved on every axis that matters and gained accuracy doing it** — both fairness gaps roughly halved with no cost to predictive performance. The one regression (FPR Gap, +0.0236) is worth being honest about rather than hiding: splitting `foreign_worker` and `other_debtors` into frequency-bucket features changed the false-positive distribution between groups even as it fixed demographic parity and TPR. Logistic Regression's fairness also improved, at a small (0.7%) accuracy cost — a real fairness-accuracy tradeoff, not a free lunch, and the pipeline reports it as one rather than rounding it away.

`foreign_worker` dropped out of LR's top-5 feature importances entirely after mitigation — direct evidence the intervention did what it claimed, not just shuffled the bias somewhere else.

---

## Step 9 — Which mitigation strategy actually wins?

Splitting was the default — but is it the *best* option? The pipeline runs all three strategies and compares:

![Mitigation Method Comparison](charts/german_credit_mitigation_comparison.png)

| Method | Accuracy | DP Gap | EO TPR Gap |
|---|---|---|---|
| Baseline | 0.7633 | 0.0499 | 0.1083 |
| **Splitting** | 0.7667 | **0.0177** | 0.0565 |
| Reweighting | 0.7767 | 0.0252 | **0.0100** |
| Suppression | 0.7767 | 0.0573 | 0.1136 |

This is the result that makes the comparison worth running rather than assuming: **Suppression — simply deleting the flagged features — matches Reweighting's accuracy gain but makes both fairness gaps *worse* than baseline.** Removing a biased feature doesn't remove the bias if other features can reconstruct the same signal; the model just finds it elsewhere, less transparently. Reweighting wins on TPR gap, Splitting wins on DP gap, and both meaningfully beat suppression on every fairness axis while matching or beating it on accuracy. "Just drop the sensitive feature" — the most common ad hoc fix — is empirically the worst of the three options tested here.

---

## What this is actually testing

The interesting result in this run isn't that bias was found — it's *which* features turned out to be the genuine problem. `personal_status`, the column most analysts would flag first because it partially encodes gender in this dataset, **passed legitimacy testing and stayed under the ABS threshold**. `foreign_worker` and `other_debtors` — features that don't appear on anyone's standard "protected attribute" checklist — were the ones the data actually flagged, and for a reason (extreme class dominance) that a fixed checklist would never surface.

That's the core argument of the pipeline: bias doesn't live where intuition expects it. Measuring instead of assuming is what catches it.

---

## Architecture

```
run.py                 — pipeline orchestration, dataset loaders, CLI
config.py              — every tunable parameter (weights, thresholds, k-values)
data_loader.py         — CSV/URL loading, validation, preprocessing
mutual_information.py — MI computation (KSG estimator + categorical + binning fallback)
rawness.py             — Rawness Score
threshold.py           — dynamic τ computation
abs_score.py           — four-signal Attribute Bias Score
legitimacy.py          — proxy detection, conditional influence, outcome independence tests
mitigation.py          — splitting / reweighting / suppression strategies
model_evaluation.py    — RF + LR training, fairness metrics, before/after + method comparison
report.py              — console + JSON reporting
visualize.py           — all four charts above
```

Built to be dataset-agnostic — `run.py` ships with German Credit and Adult Income loaders, but any CSV with a binary outcome column works by passing `outcome_col` and `sensitive_col`.

## Running it

```bash
pip install numpy pandas scikit-learn scipy matplotlib
python run.py                              # German Credit (default)
python run.py --dataset adult              # Adult Income
python run.py --alpha 2.0                  # stricter bias threshold
python run.py --mitigation reweighting     # splitting (default) / reweighting / suppression
```

Outputs: full JSON report, console walkthrough of all 9 steps, and the four charts above in `charts/`.

---

*Author: Tanishk Gangwar — part of ongoing empirical software engineering / bias-aware ML research.*