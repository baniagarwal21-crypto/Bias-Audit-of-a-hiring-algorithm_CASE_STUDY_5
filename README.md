# Bias Audit of a Loan Approval Algorithm using AIF360 and SHAP

## 📌 Project Overview
This project investigates and mitigates bias in an AI-based loan approval system using **IBM AI Fairness 360 (AIF360)** and **SHAP (SHapley Additive exPlanations)**.

It demonstrates how machine learning models can produce unfair decisions even when sensitive attributes such as gender are excluded from training.

A synthetic dataset of 10,000 loan applicants is generated with intentionally introduced historical gender bias to simulate a real-world banking scenario.

## 🎯 Objectives
- Identify gender-based bias in loan approval predictions.
- Evaluate fairness using Demographic Parity and Equalized Odds.
- Apply bias mitigation techniques using AIF360.
- Interpret model predictions using SHAP.
- Identify proxy features that may indirectly introduce discrimination.

## 🛠️ Technologies Used
- Python
- Pandas & NumPy
- Scikit-learn
- IBM AI Fairness 360 (AIF360)
- SHAP
- Matplotlib

## ⚙️ Methodology

1. **Dataset Generation:** Created a synthetic dataset containing 10,000 loan applicant records with financial attributes and intentionally introduced gender bias.

2. **Baseline Model:** Trained a Logistic Regression model while excluding gender from the training features.

3. **Fairness Evaluation:** Measured Statistical Parity Difference, Disparate Impact Ratio, Equal Opportunity Difference, and Average Odds Difference.

4. **Bias Mitigation – Reweighing:** Applied a pre-processing technique to reduce bias in the training data.

5. **Equalized Odds Post-processing:** Applied post-processing to improve fairness in prediction error rates across groups.

6. **Model Explainability:** Used SHAP to understand individual predictions and identify the influence of proxy features.

## 📊 Key Findings
- The historical loan approval data showed a significant gender-based approval gap.
- Excluding gender from model training reduced but did not eliminate bias.
- Reweighing improved the Disparate Impact Ratio from **0.883 to 0.957**.
- Equalized Odds Post-processing improved the Average Odds Difference from **0.0468 to 0.0355** on its evaluation split.
- SHAP analysis revealed that `industry_sector`, a gender-correlated proxy feature, still influenced model decisions.

## 📁 Repository Structure

```text
Case-Study-5/
│
├── Case_Study_5.ipynb
└── README.md
```

## 🚀 How to Run

1. Clone this repository:
   ```bash
   git clone <your-repository-url>
   ```

2. Install the required libraries:
   ```bash
   pip install numpy pandas scikit-learn aif360 shap matplotlib
   ```

3. Open the notebook:
   ```bash
   jupyter notebook Case_Study_5.ipynb
   ```

4. Run all cells to reproduce the fairness audit and SHAP analysis.

## 💡 Conclusion
This case study demonstrates that removing sensitive attributes does not necessarily guarantee fairness in machine learning. Proxy variables can still introduce discrimination.

Combining fairness evaluation, bias mitigation, and model explainability helps build more transparent and responsible AI systems.

---
**Project Type:** AI/ML | Responsible AI | Algorithmic Fairness
