# ❤️ Heart Disease Prediction

Predicting whether a patient has heart disease from 13 clinical measurements, with a tuned Logistic Regression model, a focus on catching sick patients (recall), and practical suggestions for hospitals.

![Python](https://img.shields.io/badge/Python-3.10+-blue)
![scikit-learn](https://img.shields.io/badge/scikit--learn-ML-orange)
![Domain](https://img.shields.io/badge/Domain-Healthcare-red)

---

## 📌 Overview

Cardiovascular disease is the number one cause of death worldwide, and early detection saves lives. This project builds a machine learning model that flags patients likely to have heart disease, so doctors can prioritise them.

**The notebook covers:**
1. Data analysis report (EDA)
2. A prediction model, with tuning and feature selection
3. Suggestions to hospitals for early detection and prevention
4. Model comparison report
5. Report on challenges faced

> ⚕️ This is a learning project. It is meant to support a doctor's decision, not replace it.

## 📂 Dataset

- **Source:** PRCP-1016 Heart Disease dataset ([download link](https://d3ilbtxij3aepc.cloudfront.net/projects/CDS-Capstone-Projects/PRCP-1016-HeartDieseasePred.zip)), with `values.csv` (features) and `labels.csv` (target) joined on `patient_id`
- **Size:** 180 patients, 13 features, no missing values, no duplicates
- **Target:** `heart_disease_present` (100 healthy / 80 with disease, 55.6% / 44.4%)
- **Features:** age, sex, chest pain type, resting blood pressure, cholesterol, fasting blood sugar, resting ECG, max heart rate, exercise-induced angina, ST depression (oldpeak), ST slope, number of major vessels, thal test result

## 🔍 Key findings from the data analysis

- **thal test:** reversible defect has 76% disease rate vs 20% for normal
- **Exercise-induced angina:** 77% disease rate vs 29% without it
- **Major vessels:** disease rate rises from 27% (0 vessels) to 86% (3 vessels)
- **Chest pain type 4** has a 72% disease rate
- Sick patients reach a **lower max heart rate** (140 vs 157 bpm on average) and have **higher ST depression** (1.49 vs 0.63)
- Strongest correlations with disease: `thal_reversible_defect` (+0.53), `thal_normal` (−0.53), exercise angina (+0.45), major vessels (+0.42)
- Fasting blood sugar shows almost no link with disease in this data

## 🛠️ Method

```
Merge files → EDA → One-hot encode → Stratified 80/20 split → Scale (train only)
→ 6 baseline models → Tune with GridSearchCV + feature selection → Ensemble → Final check
```

- **Split:** 144 train / 36 test, stratified to keep the disease ratio
- **Encoding:** one-hot for `thal`, chest pain type, ECG results and ST slope (22 input columns)
- **No leakage:** scaler and feature selection are fitted on training data only (inside a Pipeline)
- **Tuning:** `GridSearchCV` with `SelectKBest` feature selection, using training data only
- **Reliable estimate:** the final model is also scored with 5-fold × 10-repeat cross-validation on all 180 patients, because 36 test patients is very few

## 📊 Results

### Baseline models

| Model | CV Accuracy | Test Accuracy | Recall | F1 |
|---|---|---|---|---|
| KNN | 0.827 | 0.833 | 0.938 | 0.833 |
| SVM | 0.820 | 0.833 | 0.875 | 0.824 |
| Logistic Regression | 0.813 | 0.861 | 0.938 | 0.857 |
| Random Forest | 0.813 | 0.889 | 0.938 | 0.882 |
| Decision Tree | 0.750 | 0.806 | 0.750 | 0.774 |
| Gradient Boosting | 0.743 | 0.917 | 1.000 | 0.914 |

Models were ranked by cross-validation accuracy, not by the test score, because the test set is tiny.

### After tuning (cross-validation accuracy on training data)

| Model | Before | After | Gain |
|---|---|---|---|
| **Logistic Regression** (C=0.1, top 8 features) | 0.803 | **0.840** | +0.037 |
| SVM (C=3, top 8 features) | 0.815 | 0.834 | +0.019 |
| Random Forest (depth 3) | 0.792 | 0.827 | +0.035 |
| Voting Ensemble | n/a | 0.817 | n/a |

### Final model: tuned Logistic Regression

**On the 36-patient test set:** accuracy 0.89, precision 0.83, **recall 0.94** (15 of 16 sick patients found), F1 0.88.

**More reliable estimate (50 cross-validation folds on all 180 patients):**

| Metric | Score |
|---|---|
| Accuracy | 0.834 ± 0.059 |
| Precision | 0.841 ± 0.087 |
| Recall | 0.784 ± 0.089 |
| F1 | 0.807 ± 0.071 |
| ROC-AUC | **0.895 ± 0.047** |

Use the cross-validated numbers when judging the model. The 36-patient test result is a single small sample and looks better than the average.

**Why Logistic Regression:** it scored the best tuned cross-validation accuracy, it is easy to explain to doctors, and its ROC-AUC of about 0.9 shows good ability to separate sick from healthy patients.

## 🏥 Suggestions for hospitals (Task 3)

1. **Screen early:** run the model on every patient with chest pain or an ECG / stress test, and send high-risk patients to a cardiologist quickly.
2. **Record the key measurements every time:** chest pain type, thal test, major vessels, ST depression, exercise angina and max heart rate.
3. **Run prevention camps:** free blood pressure, sugar and cholesterol checks, with advice on diet, exercise, smoking and warning signs.
4. **Follow up medium-risk patients** after about 6 months.
5. **Keep improving the model:** log predictions with real outcomes, check accuracy every few months and retrain.
6. **Collect more data** (smoking, family history, BMI, diabetes) and validate on other hospitals' data.
7. **Protect patient privacy:** consent, anonymised data, restricted access.
8. **Be honest about limits:** a low score does not mean zero risk, and symptomatic patients must still be examined.

## 🧗 Challenges faced

| Challenge | Technique | Reason |
|---|---|---|
| Very small data (180 rows) | Repeated cross-validation | One 36-patient test is unreliable |
| Overfitting risk | Shallow trees, regularised Logistic Regression, feature selection | Small data is easy to memorise |
| Text and coded columns | One-hot encoding | Chest pain codes 1 to 4 are categories, not an order |
| Different scales | StandardScaler fitted on train only | Needed for KNN, SVM, Logistic Regression, and avoids leakage |
| Missing a sick patient is the costly error | Tracked recall, not only accuracy | A missed patient can be a life threat |
| Slightly unequal classes | Stratified split, checked F1 and recall | Keeps the same ratio in train and test |
| Outliers | Kept | They are real patient readings |

## ⚠️ Limitations

- Only 180 patients from one dataset, so results may not hold at another hospital.
- Cross-validated recall is about 78%, which means some sick patients would still be missed.
- Tuning was done on the training part only, so the cross-validated scores are slightly optimistic.

## 🚀 How to run

```bash
git clone https://github.com/vivinmanoharan797-ops/heart-disease-prediction.git
cd heart-disease-prediction
pip install -r requirements.txt
jupyter notebook PRCP_1016_Heart_disease_prediction_.ipynb
```

Download the dataset zip from the link above. The notebook looks for it at `/content/` (a Google Colab path), so change `zip_path` in the "Load the data" cell to where you saved it. The notebook saves the tuned model as `heart_model_improved.joblib`.

## 📁 Project structure

```
heart-disease-prediction/
├── PRCP_1016_Heart_disease_prediction_.ipynb
├── README.md
└── requirements.txt
```

## 🧰 Tech stack

Python · Pandas · NumPy · scikit-learn · Matplotlib · Seaborn · Joblib

## 👤 Author

**Vivin**
GitHub: [@vivinmanoharan797-ops](https://github.com/vivinmanoharan797-ops)
