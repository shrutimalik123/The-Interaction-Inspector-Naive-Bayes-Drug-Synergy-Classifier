# 🩺 The Interaction Inspector: Naive Bayes Drug Synergy Classifier

An interactive Supervised Learning simulation designed to teach **Naive Bayes Classifiers**, **Conditional Probability**, and the **Naive Independence Assumption** from scratch. You play as a Clinical Pharmacy Informatics Specialist building an automated Electronic Health Record (EHR) safety net that calculates the mathematical probability of drug-drug interactions to flag toxic patient prescriptions.

## 🎓 Learning Objectives

This project focuses on teaching:
* **Naive Bayes Classification:** A probabilistic classification family rooted in Bayes' Theorem, highly effective for fast diagnostic and text sorting systems.
* **The Naive Independence Assumption:** Understanding how treating multi-dimensional features as entirely independent simplifies conditional math calculations.
* **Prior vs. Posterior Distributions:** Distinguishing baseline historical data rates ($P(C)$) from localized, updated target probabilities ($P(C \mid X)$).
* **Maximum A Posteriori (MAP) Decision Rules:** Evaluating competing class probability scores to output a hard, highest-likelihood binary decision.

---

## ✨ Features

* **Clinical Informatics Workflow:** Contextualizes probabilistic data classification within an automated patient safety net and pharmacy alert system.
* **Step-by-Step Probability Tally:** Breaks down the math transparently, exposing Prior, Likelihood, and Posterior numerators side-by-side.
* **Multi-Categorical Feature Mapping:** Maps discrete categorical elements (Drug Class Mixes + Patient Age Cohorts) rather than raw continuous distance measurements.
* **Dependency-Free Implementation:** Programmed using nothing but base Python dictionary lookups and math expressions—no library frameworks required.

---

## 🚀 How to Run the Game

### 1. Prerequisites
You only need **Python 3** installed.

### 2. Setup and Execution
1.  **Clone the Repo:**
    ```bash
    git clone [https://github.com/YOUR_USERNAME/interaction-inspector-naive-bayes.git](https://github.com/YOUR_USERNAME/interaction-inspector-naive-bayes.git)
    cd interaction-inspector-naive-bayes
    ```
2.  **Save the Code:** Save the provided script as `interaction_bayes.py`.
3.  **Run the Script:**
    ```bash
    python interaction_bayes.py
    ```

### 3. Gameplay Instructions
1.  **Analyze Historical EHR Logs:** Inspect past safety profiles tracking category combinations and clinical labels ($0 = \text{Safe}$, $1 = \text{Critical Interaction}$).
2.  **Observe Prior Extraction:** Watch the algorithm calculate the base historical balance of your training records automatically.
3.  **Submit a New Order Request:** Track the system as a high-risk simulation profile ($NSAID+BloodThinner$ for an $Elderly$ patient) is passed into the validator.
4.  **Audit the MAP Decision:** Review the final computed posterior probabilities to see if the engine flags the order or clears it for dispensing.

---

## 🧠 Code Structure Highlights

### Conditional Likelihood Extraction
The system evaluates feature subsets within isolated class environments to calculate separate conditional fractions.

```python
# Calculating P(Feature | Class) for the Critical Interaction group
critical_cases = [c for c in history if c["label"] == 1]
p_mix_given_critical = sum(1 for c in critical_cases if c["features"][0] == test_mix) / len(critical_cases)
p_cohort_given_critical = sum(1 for c in critical_cases if c["features"][1] == test_cohort) / len(critical_cases)

