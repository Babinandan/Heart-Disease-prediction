# 🫀 Heart Disease Prediction using Machine Learning

A machine learning project that predicts heart disease in patients using **multiple classification algorithms**, built on the UCI Heart Disease dataset.

---

## 📊 Dataset
- **Source:** UCI Heart Disease Dataset (Cleveland Clinic)
- **Rows:** 303 patients | **Columns:** 14 (13 features + 1 target)
- **Target:** `1` = Has Heart Disease, `0` = No Heart Disease

| Column | Description |
|--------|-------------|
| `age` | Age in years |
| `sex` | 1 = Male, 0 = Female |
| `cp` | Chest pain type (0–3) |
| `trestbps` | Resting blood pressure (mm Hg) |
| `chol` | Serum cholesterol (mg/dl) |
| `thalach` | Max heart rate achieved |
| `exang` | Exercise induced angina (1=Yes, 0=No) |
| `oldpeak` | ST depression induced by exercise |
| `target` | Heart disease present (1=Yes, 0=No) |

---

## 🤖 Algorithms Used

This project imports and compares **4 Machine Learning classification algorithms**:

| # | Algorithm | Description |
|---|-----------|-------------|
| 1 | **K Neighbors Classifier** | Predicts based on K nearest similar patients |
| 2 | **Support Vector Classifier** | Finds the best boundary to separate disease vs no disease |
| 3 | **Decision Tree Classifier** | Makes predictions using a tree of medical conditions |
| 4 | **Random Forest Classifier** | Combines multiple decision trees for better accuracy |

---

## 🛠️ Technologies Used
`Python` `Pandas` `NumPy` `Scikit-learn` `Matplotlib` `Seaborn` `Jupyter Notebook`

