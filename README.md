<div align="center">

# 🩺 Diabetes Prediction with Machine Learning

**End-to-end clinical risk classification pipeline evaluating supervised ML models on diagnostic health indicators.**

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/lutviabdullah/mldiabetes/blob/main/Diabetes_Prediction_Machine_Learning.ipynb)
[![GitHub last commit](https://img.shields.io/github/last-commit/lutviabdullah/mldiabetes?style=flat-square)](https://github.com/lutviabdullah/mldiabetes/commits/main)
[![GitHub repo size](https://img.shields.io/github/repo-size/lutviabdullah/mldiabetes?style=flat-square)](https://github.com/lutviabdullah/mldiabetes)
[![Python](https://img.shields.io/badge/Python-3.10%2B-blue?style=flat-square&logo=python&logoColor=white)](https://www.python.org/)
[![Scikit-Learn](https://img.shields.io/badge/Scikit--Learn-ML%20Pipeline-F7931E?style=flat-square&logo=scikit-learn&logoColor=white)](https://scikit-learn.org/)

[▶ Run in Google Colab](https://colab.research.google.com/github/lutviabdullah/mldiabetes/blob/main/Diabetes_Prediction_Machine_Learning.ipynb) • [📓 View Notebook](Diabetes_Prediction_Machine_Learning.ipynb) • [🐛 Report Issue](https://github.com/lutviabdullah/mldiabetes/issues)

</div>

---

> [!IMPORTANT]
> **Interactive Notebook:** Click the **Open in Colab** badge above to run every cell, modify feature thresholds, and test predictions directly in your browser with zero local setup.

## 🔄 Machine Learning Workflow

```mermaid
flowchart LR
    A[Raw Diagnostic Data] --> B[Exploratory Data Analysis]
    B --> C[Missing Value Imputation & Scaling]
    C --> D[Train / Test Split]
    D --> E{Model Training & Tuning}
    E --> F[Logistic Regression]
    E --> G[Random Forest / XGBoost]
    E --> H[SVM / KNN]
    F & G & H --> I[ROC-AUC, Recall & F1 Evaluation]
```

---

## 📂 Interactive Project Explorer

<details>
<summary><b>📊 1. Dataset Features & Clinical Variables (Click to expand)</b></summary>
<br>

| Feature | Description | Clinical Relevance |
| :--- | :--- | :--- |
| `Pregnancies` | Number of times pregnant | Gestational diabetes history risk factor |
| `Glucose` | Plasma glucose concentration (2-hr OGTT) | Primary glycemic indicator |
| `BloodPressure` | Diastolic blood pressure (mm Hg) | Cardiometabolic comorbidity marker |
| `SkinThickness` | Triceps skinfold thickness (mm) | Subcutaneous adiposity proxy |
| `Insulin` | 2-Hour serum insulin (mu U/ml) | Insulin resistance & beta-cell response |
| `BMI` | Body mass index ($\text{kg/m}^2$) | Core metabolic syndrome metric |
| `DiabetesPedigreeFunction` | Genetic predisposition score | Family history weighting |
| `Age` | Age in years | Longitudinal risk stratification |
| `Outcome` | Target class (`0` = Non-Diabetic, `1` = Diabetic) | Binary classification label |

</details>

<details>
<summary><b>⚙️ 2. Run Locally in VS Code / Jupyter (Click to expand)</b></summary>
<br>

```bash
# 1. Clone the repository
git clone https://github.com/lutviabdullah/mldiabetes.git
cd mldiabetes

# 2. Create and activate a virtual environment
python3 -m venv .venv
source .venv/bin/activate

# 3. Install core dependencies and open the notebook
pip install numpy pandas scikit-learn matplotlib seaborn jupyter
jupyter notebook Diabetes_Prediction_Machine_Learning.ipynb
```

</details>

<details>
<summary><b>📈 3. Model Comparison & Key Metrics (Click to expand)</b></summary>
<br>

> [!TIP]
> In clinical screening tasks, prioritize **Recall (Sensitivity)** and **ROC-AUC** alongside Accuracy to minimize false negatives.

| Model | Accuracy | Precision | Recall | F1-Score | ROC-AUC |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Logistic Regression | — | — | — | — | — |
| Random Forest | — | — | — | — | — |
| Support Vector Machine (SVM) | — | — | — | — | — |
| *Best Tuned Model* | **—** | **—** | **—** | **—** | **—** |

*(Update the placeholders above with your final cross-validation scores from `Diabetes_Prediction_Machine_Learning.ipynb`.)*

</details>

<details>
<summary><b>🗂️ 4. Repository Structure (Click to expand)</b></summary>
<br>

```text
mldiabetes/
