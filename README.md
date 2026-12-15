<div align="center">

# 🩺💖 Predictive Health & Diabetes Risk ML

**Turning clinical screening markers into early, interpretable risk insights — bridging machine learning, preventive health, and human-centered care.**

[![Open In Colab](https://img.shields.io/badge/Open%20in%20Colab-Run%20Notebook-F9AB00?style=for-the-badge&logo=googlecolab&logoColor=white)](https://colab.research.google.com/github/lutviabdullah/mldiabetes/blob/main/Diabetes_Prediction_Machine_Learning.ipynb)
[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![Jupyter](https://img.shields.io/badge/Notebook-Jupyter-F37626?style=for-the-badge&logo=jupyter&logoColor=white)](Diabetes_Prediction_Machine_Learning.ipynb)
[![Domain](https://img.shields.io/badge/Focus-Preventive%20Health%20%26%20ML-E91E63?style=for-the-badge&logo=heart&logoColor=white)](#-interactive-project-explorer)
[![Last Commit](https://img.shields.io/github/last-commit/lutviabdullah/mldiabetes?style=for-the-badge&color=5C6BC0)](https://github.com/lutviabdullah/mldiabetes/commits/main)

[▶ Launch in Colab](https://colab.research.google.com/github/lutviabdullah/mldiabetes/blob/main/Diabetes_Prediction_Machine_Learning.ipynb) • [📓 Inspect Notebook](Diabetes_Prediction_Machine_Learning.ipynb) • [🧭 End-to-End Flow](#-end-to-end-clinical-ml-pipeline) • [📂 Interactive Explorer](#-interactive-project-explorer)

</div>

---

> [!TIP]
> **Zero-setup playground 🩺✨:** Click **Open in Colab** above to run `Diabetes_Prediction_Machine_Learning.ipynb` straight in your browser — explore the visual distributions, test feature thresholds, and inspect model predictions without installing anything locally.

## 🧭 End-to-End Clinical ML Pipeline

```mermaid
flowchart LR
    A["🩺 Clinical Screening Data"] --> B["🔍 EDA & Cohort Checks"]
    B --> C["🧼 Imputation & Scaling"]
    C --> D["⚖️ Train / Test & CV Split"]
    D --> E{"🤖 Model Arena"}
    E --> F["📈 Logistic Regression"]
    E --> G["🌲 Random Forest"]
    E --> H["🚀 Gradient Boosting / SVM"]
    F & G & H --> I["📏 Recall & ROC-AUC Audit"]
    I --> J["💡 Early Risk Insights"]
```

---

## 📂 Interactive Project Explorer

<details open>
<summary><b>💖 1. Why This Matters (Click to collapse/expand)</b></summary>
<br>

Early metabolic risk rarely shows up as a single isolated number — glucose levels, BMI, blood pressure, family history, and age interact quietly long before a formal diagnosis.

`CLINICAL BIOMARKERS → FEATURE SIGNALS → RISK STRATIFICATION → PREVENTIVE CARE`

This project builds an end-to-end supervised machine learning pipeline in `Diabetes_Prediction_Machine_Learning.ipynb` to surface high-signal diagnostic patterns, benchmark classifiers fairly, and translate model outputs into clear, screening-friendly health insights.

</details>

<details>
<summary><b>🧪 2. End-to-End Notebook Walkthrough (<code>Diabetes_Prediction_Machine_Learning.ipynb</code>)</b></summary>
<br>

| Stage | Notebook Focus | What Happens Here |
| :--- | :--- | :--- |
| **01 · Discovery** | Data Ingestion & Auditing | Inspects feature distributions, class balance, and physiologically implausible zero values |
| **02 · Prep** | Cleaning & Preprocessing | Handles missing/zero clinical readings, scales continuous biomarkers, and prepares clean splits |
| **03 · Modeling** | Supervised Training | Trains and compares interpretable baselines alongside tree-based and margin classifiers |
| **04 · Evaluation** | Cross-Validation & Diagnostics | Benchmarks Recall, Precision, F1, and ROC-AUC to balance sensitivity against false alarms |
| **05 · Translation** | Preventive Health Takeaways | Highlights top predictive biomarkers to support earlier screening and lifestyle intervention |

</details>

<details>
<summary><b>🧬 3. Clinical Biomarker Dictionary</b></summary>
<br>

| Biomarker | What It Measures | Clinical Role |
| :--- | :--- | :--- |
| `Pregnancies` | Number of pregnancies | Captures gestational diabetes risk history |
| `Glucose` | 2-hour plasma glucose (OGTT) | Primary glycemic control indicator |
| `BloodPressure` | Diastolic blood pressure (mm Hg) | Cardiometabolic comorbidity marker |
| `SkinThickness` | Triceps skinfold thickness (mm) | Subcutaneous adiposity proxy |
| `Insulin` | 2-hour serum insulin (mu U/ml) | Insulin resistance & beta-cell response signal |
| `BMI` | Body mass index ($\text{kg/m}^2$) | Core metabolic risk factor |
| `DiabetesPedigreeFunction` | Genetic predisposition score | Family history risk weighting |
| `Age` | Age in years | Longitudinal risk stratification |
| `Outcome` | Diagnostic target (`0` / `1`) | Binary classification label |

</details>

<details>
<summary><b>📊 4. Model Benchmarking & Clinical Scorecard</b></summary>
<br>

> [!NOTE]
> In preventive health screening, raw accuracy can be misleading when classes are imbalanced — **Recall (Sensitivity)** and **ROC-AUC** are prioritized so high-risk individuals aren't missed.

| Model | Accuracy | Precision | Recall | F1-Score | ROC-AUC | Status |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Logistic Regression | — | — | — | — | — | Interpretable Baseline |
| Random Forest | — | — | — | — | — | Ensemble |
| Support Vector Machine (SVM) | — | — | — | — | — | Margin Classifier |
| *Selected Champion* | **—** | **—** | **—** | **—** | **—** | **Recommended** |

*(Fill in your final validation scores from the evaluation cells in `Diabetes_Prediction_Machine_Learning.ipynb`.)*

</details>

<details>
<summary><b>💻 5. Quickstart: Run Locally</b></summary>
<br>

```bash
# 1. Clone the repository
git clone [https://github.com/lutviabdullah/mldiabetes.git](https://github.com/lutviabdullah/mldiabetes.git)
cd mldiabetes

# 2. Create and activate a clean virtual environment
python3 -m venv .venv
source .venv/bin/activate

# 3. Install core dependencies & open the notebook
pip install numpy pandas scikit-learn matplotlib seaborn jupyter
jupyter notebook Diabetes_Prediction_Machine_Learning.ipynb
```

</details>

<details>
<summary><b>🗂️ 6. Repository Structure</b></summary>
<br>

```text
mldiabetes/
├── Diabetes_Prediction_Machine_Learning.ipynb   # End-to-end EDA, preprocessing, modeling & evaluation
└── README.md                                    # Interactive project guide & quick-launch hub
```

</details>

---

## 🌱 What's Next
- [ ] Pin final evaluation metrics and confusion matrix / ROC plots directly inside the scorecard
- [ ] Add SHAP feature-contribution plots for individual risk explainability
- [ ] Wrap the top model in a lightweight **Streamlit** interactive health-risk demo

<div align="center">

*Built with curiosity, clean clinical data, and a soft spot for preventive health 🩺✨*

</div>
