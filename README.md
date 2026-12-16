<div align="center">

# 🩺 Metabolic Risk Stratification & Clinical Triage
### *From Binary Diabetes Classification to Leak-Free, Calibrated Decision Intelligence*

[![Python](https://img.shields.io/badge/Python-3.11%2B-2E6F5E?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-Pipeline%20%26%20Calibration-182622?style=for-the-badge&logo=scikitlearn&logoColor=white)](https://scikit-learn.org/)
[![SHAP](https://img.shields.io/badge/Explainability-SHAP%20Values-D97742?style=for-the-badge)](https://shap.readthedocs.io/)
[![Domain](https://img.shields.io/badge/Focus-Clinical%20%26%20Public%20Health%20ML-2E6F5E?style=for-the-badge)](#-clinical-triage-simulation)

[**🧭 Overview**](#-overview) · [**🧪 Pipeline Architecture**](#-interactive-pipeline-explorer) · [**📊 Model Evolution**](#-model-evolution-baseline--calibrated-pipeline) · [**🩺 Triage Demo**](#-clinical-triage-simulation) · [**🗂️ Repo Map**](#-repository-map) · [**🚀 Quickstart**](#-quickstart)

</div>

---

## 🧭 Overview

Standard diabetes prediction tutorials often scale features before splitting data, treat biologically impossible zero measurements (`Glucose = 0`, `BMI = 0`, `Insulin = 0`) as valid lab readings, and return a raw `0` or `1` without uncertainty estimates or clinical guidance.

This repository documents an end-to-end upgrade on the **768-record PIMA clinical dataset** (`diabetes.csv`):
* **Baseline Model (`Diabetes_Prediction_Machine_Learning.ipynb`):** A `StandardScaler` + `Linear SVM` benchmark achieving **77.27% test accuracy** (`119 / 154` correct; `+12.2 pp` lift over the `65.10%` majority baseline).
* **Upgraded Decision Engine (`ML_Diabetes_Decision.ipynb`):** A **leak-free `scikit-learn` pipeline** combining missing-lab imputation (`add_indicator=True`), metabolic feature engineering (`HOMA-IR` proxy, `Glucose/BMI` ratio, ADA/WHO screening cutoffs), **10-fold stratified cross-validation**, **sigmoid probability calibration**, and **patient-level SHAP triage recommendations**.

---

## 🧪 Interactive Pipeline Explorer

Click any stage below to inspect the clinical logic and engineering choices behind the model:

<details open>
<summary><strong>1. Clinical Data Hygiene & Zero-Leakage Preprocessing</strong></summary>
<br>

* **Biologically Invalid Zeros $\rightarrow$ `NaN`:** In `diabetes.csv`, zero values in `Glucose`, `BloodPressure`, `SkinThickness`, `Insulin`, and `BMI` represent unrecorded measurements rather than true physiological zeros. These are converted to `np.nan` prior to modeling.
* **Missingness as Clinical Signal:** `SimpleImputer(strategy="median", add_indicator=True)` runs strictly *inside* the `Pipeline` after `train_test_split`, preventing test-set distribution leakage while preserving binary missing-lab indicators.
* **Schema-Safe Transformations:** `.set_output(transform="pandas")` preserves feature names across preprocessing steps so inference on new patient records runs cleanly without unlabeled-array warnings.
</details>

<details>
<summary><strong>2. Metabolic & Nutritional Feature Engineering</strong></summary>
<br>

Raw biomarkers are transformed into clinically interpretable metabolic indicators:
* **`HOMA_IR_proxy`:** $(\text{Glucose} \times \text{Insulin}) / 405$ — approximates insulin resistance and combined glycemic–insulinemic load.
* **`Glucose_BMI_ratio` & `Age_BMI_interaction`:** Captures non-linear compounding risk across age and adiposity.
* **ADA / WHO Screening Flags:** Binary indicators for impaired fasting glucose ($\text{Glucose} \ge 100\text{ mg/dL}$) and clinical obesity ($\text{BMI} \ge 30\text{ kg/m}^2$).
</details>

<details>
<summary><strong>3. 10-Fold Stratified Benchmarking & Probability Calibration</strong></summary>
<br>

* **Multi-Model Evaluation:** Benchmarks regularized `LogisticRegression (L2)`, `Linear SVM`, `RandomForestClassifier`, and `HistGradientBoostingClassifier` across **ROC-AUC**, **PR-AUC**, **Recall (Sensitivity)**, and **F1** using 10-fold `StratifiedKFold`.
* **Sigmoid Probability Calibration:** Wraps the gradient-boosted pipeline in `CalibratedClassifierCV(method="sigmoid", cv=5)` and evaluates calibration quality via **Brier Score**.
* **Screening-Oriented Thresholding:** Applies a `0.35` classification cutoff (rather than the default `0.50`) to prioritize sensitivity and reduce missed high-risk cases.
</details>

---

## 📊 Model Evolution: Baseline → Calibrated Pipeline

| Dimension | V1: Baseline Classifier | V2: Calibrated Decision Engine |
| :--- | :--- | :--- |
| **Notebook** | `Diabetes_Prediction_Machine_Learning.ipynb` | `ML_Diabetes_Decision.ipynb` |
| **Preprocessing** | Global `StandardScaler` on raw values | Leak-free `Pipeline` (`NaN` zero-fix + median imputation + missingness flags) |
| **Feature Space** | 8 raw clinical features | 8 raw features + 5 engineered metabolic features + missingness indicators |
| **Estimator** | `SVC(kernel="linear")` | `HistGradientBoostingClassifier` + `CalibratedClassifierCV` |
| **Validation** | Single 80/20 split (`77.27%` accuracy) | 10-fold `StratifiedKFold` (`ROC-AUC`, `PR-AUC`, `Recall`, `F1`, `Brier Score`) |
| **Output & UX** | Binary `"diabetic"` / `"not diabetic"` string | Calibrated risk probability, 3-tier clinical protocol, and top 3 SHAP drivers |

<details>
<summary><strong>🖼️ View Baseline Diagnostic Visuals Included in Repo</strong></summary>
<br>

* `Diabetes 1 .png` — Class distribution & feature separation diagnostics from the baseline study.
* `Diabates 2 .png` — Baseline model evaluation & prediction behavior visual.
</details>

---

## 🩺 Clinical Triage Simulation

`assess_patient_risk(patient_record)` converts individual biomarker inputs into a calibrated probability, assigns a care tier, and surfaces the top three SHAP drivers behind that prediction:

<details>
<summary><strong>Click to inspect sample patient input & structured triage output</strong></summary>
<br>

**Input Record:**
```json
{
  "Pregnancies": 5,
  "Glucose": 166,
  "BloodPressure": 72,
  "SkinThickness": 19,
  "Insulin": 175,
  "BMI": 25.8,
  "DiabetesPedigreeFunction": 0.587,
  "Age": 51
}
