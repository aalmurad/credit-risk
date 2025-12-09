# Credit Risk Prediction Using Random Forest (AUC 0.79)

This project builds a machine learning model to predict **credit default risk** using the well-known **German Credit Dataset**.  
The goal is to classify customers as **good credit** (0) or **high-risk** (1), helping financial institutions make informed lending decisions.

The final tuned Random Forest model achieves:

- **Accuracy:** 0.75  
- **ROC-AUC:** 0.79  
- **Recall (risky clients):** 0.91  
- **F1-score (risky clients):** 0.84  

These results indicate a model that is **highly effective at identifying high-risk borrowers**, making it suitable for risk-averse lending environments.

---

## Project Structure

│── credit_risk_notebook.ipynb
│── README.md
│── requirements.txt



---

## Project Objectives

1. Perform **Exploratory Data Analysis (EDA)** to understand risk patterns  
2. Preprocess categorical & numerical data  
3. Apply **Random Forest Classification**  
4. Tune hyperparameters using **GridSearchCV**  
5. Evaluate the model using:
   - Accuracy  
   - Confusion Matrix  
   - Classification Report  
   - ROC-AUC Score  
6. Identify key drivers of credit default through **feature importance**

---

## Dataset Overview

The dataset contains **1,000 customers** and **20 features**, including:

- Loan amount  
- Loan duration  
- Checking account status  
- Purpose of the loan  
- Age  
- Savings / assets  
- Employment history  
- Credit history  
- Housing  
- Installment rate  
- Number of credits  

The **target variable** is:

- `0` → Good credit  
- `1` → Bad credit (high risk)

---

## Exploratory Data Analysis (EDA)

Key insights from EDA:

- **Loan Amount:** Higher amounts strongly correlate with higher default risk  
- **Loan Duration:** Longer loans show significantly higher risk  
- **Purpose:** Business, used cars, and appliances are the highest-risk loan purposes  
- **Account Status:** Customers with *no checking account* show the highest default rates  
- **Age:** Younger borrowers tend to default more  
- **Savings < 100 DM** is a strong risk indicator  

---

## Preprocessing

Main preprocessing steps:

- One-hot encoding of categorical features (`pd.get_dummies`)  
- Splitting data into **train/test** using `train_test_split` with `stratify=y` to preserve class balance  
- Keeping all important categories for interpretability  
- Preparing a fully numeric feature matrix for the Random Forest model

---

## Model Training

Baseline model:


from sklearn.ensemble import RandomForestClassifier

model = RandomForestClassifier(
    n_estimators=500,
    random_state=42
)

Then improved using GridSearchCV with a parameter grid:

from sklearn.model_selection import GridSearchCV

param_grid = {
    'n_estimators': [200, 500],
    'max_depth': [None, 10],
    'min_samples_split': [2, 10],
    'min_samples_leaf': [1, 5]
}

rf = RandomForestClassifier(random_state=42)

grid_search = GridSearchCV(
    estimator=rf,
    param_grid=param_grid,
    cv=5,
    scoring='roc_auc',
    n_jobs=-1
)

grid_search.fit(X_train, y_train)
best_model = grid_search.best_estimator_

Using the best model:

Accuracy: 0.75
Confusion matrix:
[[ 23  37]
 [ 13 127]]

Classification Report

Class 0 (good credit):
Precision: 0.64
Recall: 0.38
F1-score: 0.48

Class 1 (high risk):
Precision: 0.77
Recall: 0.91
F1-score: 0.84
ROC-AUC: 0.79

Interpretation:

The model is very strong at detecting high-risk customers (recall ≈ 0.91).

It is more conservative in labelling customers as safe (class 0), which is acceptable in a risk-averse lending context.

Feature Importances

Top features influencing default risk:
Loan amount
Loan duration
No checking account
Age
Checking balance < 100 DM
Critical credit history / existing credits
Present residence duration
Installment rate
Loan purpose (e.g., car, appliances, business)

These features align with real-world credit scoring logic:
higher exposure, weaker banking history, and low savings all increase risk.

Future Improvements

Try Balanced Random Forest or other imbalance-aware methods
Experiment with XGBoost or LightGBM for gradient boosting
Tune probability thresholds based on business cost (loss from defaults vs lost good customers)
Add SHAP or other explainability tools for deeper interpretation
Wrap the model into a simple API or web app (e.g., Flask, FastAPI, or Streamlit)

Conclusion

This project demonstrates the full workflow of a credit risk modelling pipeline:

Exploratory Data Analysis
Data preprocessing
Random Forest training
Hyperparameter tuning with GridSearchCV
Evaluation with ROC-AUC, confusion matrix, and class-wise metrics
Interpretation of key risk drivers via feature importance

The final model can support banks and lenders by ranking customers by default probability and informing lending, pricing, and risk management decisions.

Author

Abdullah Almurad
Electrical & Electronic Engineer • Aspiring Data Scientist / ML Engineer