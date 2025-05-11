
# 🏡 Housing Price Prediction with Linear Regression

This project predicts housing prices using a regression model trained on a dataset that includes location, income, and housing characteristics.

## 🔍 Overview

- **Goal**: Predict the *Median House Value* using features like median income, total rooms, and proximity to the ocean.
- **Dataset**: Cleaned and enriched housing data with one-hot encoding for categorical features.
- **Tech Stack**:
  - Python (Pandas, NumPy)
  - Scikit-learn
  - Matplotlib & Seaborn
  - Jupyter Notebook / VS Code

---

## 📊 EDA (Exploratory Data Analysis)

Visual insights include:
- Total rooms vs median house value
- Median income vs house value
- Correlation heatmap of all numeric features

---

## ⚙️ Machine Learning

- **Model**: Linear Regression
- **Preprocessing**:
  - One-hot encoding of `Ocean proximity`
  - Feature scaling via `StandardScaler`
- **Performance**:
  - R² score (train/test) reported in notebook
- **Feature Importance**:
  - Median income is the most predictive variable
  - Room and household counts are also influential

---

## 📈 Visualizations

- ✅ Correlation heatmap
- ✅ Actual vs Predicted scatter plot
- ✅ Line plot of sorted sample predictions (2000 samples)

---

## 📁 Files

- `Housing_Price_Prediction.ipynb` – Full notebook with data prep, modeling, and evaluation
- `housing_data.csv` – Source dataset

---

## 🚀 Future Improvements

- Add XGBoost or Random Forest for comparison
- Include MAE, RMSE in evaluation
- Wrap preprocessing and modeling in a pipeline

---

## 🧠 Author Notes

This project demonstrates the application of regression modeling for real-world numeric prediction problems, suitable for portfolio or job interviews.
