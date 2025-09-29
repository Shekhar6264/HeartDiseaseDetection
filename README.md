# Heart Disease Prediction using Machine Learning

This project demonstrates a complete machine learning workflow to predict **heart disease severity** using the [Heart Disease UCI dataset](https://www.kaggle.com/datasets/redwankarimsony/heart-disease-data). Multiple classifiers are trained and evaluated, and insights from feature importance and visualization are provided.

---

## 🔹 Dataset

- Source: [Kaggle](https://www.kaggle.com/datasets/redwankarimsony/heart-disease-data)  
- File: `heart_disease_uci.csv`  
- Features include:
  - **Numerical:** `age`, `trestbps`, `chol`, `thalach`, `oldpeak`, `ca`
  - **Categorical:** `sex`, `cp`, `fbs`, `restecg`, `exang`, `slope`, `thal`
- Target variable: `num` (heart disease presence/severity)
  - `0` → No disease
  - `1–4` → Increasing severity levels

---

## 🔹 Project Structure

- **Data Preprocessing**
  - Missing values handled using `SimpleImputer`
  - Numerical features scaled using `StandardScaler`
  - Categorical features encoded using `OneHotEncoder`

- **Exploratory Data Analysis (EDA)**
  - Distribution plots for target classes
  - Feature vs target visualizations (histograms, boxplots, count plots)
  - Correlation heatmap of numerical features

- **Modeling**
  - Four classifiers trained using pipelines:
    1. Logistic Regression
    2. Random Forest
    3. Support Vector Machine (SVM)
    4. K-Nearest Neighbors (KNN)
  - All models use `ColumnTransformer` pipelines for preprocessing

- **Evaluation**
  - Metrics: `accuracy`, `precision`, `recall`, `f1-score`, `confusion matrix`
  - Comparison of model performance on the test set
  - Confusion matrix visualization for the best-performing model (SVM)

- **Feature Importance**
  - Random Forest used to identify top 10 most important features
  - Visualized using bar plots

---

## 🔹 Installation & Requirements

Install necessary libraries:

```bash
pip install pandas numpy matplotlib seaborn scikit-learn kagglehub
