# -*- coding: utf-8 -*-
"""Logistic Regression & RF(animal shelter).ipynb


Purpose: The goal of this project is to build a machine learning model to predict the outcome of animals at an animal shelter, specifically focusing on whether an animal is adopted or not. The project uses a dataset from an animal shelter and employs classification models, including Logistic Regression and a Voting Classifier.

The project steps include:

- Loading the dataset from a CSV file named "aac_full.csv".

- Cleaning the data by dropping rows with unknown values and converting categorical features to numeric using one-hot encoding with pd.get_dummies.

- Splitting the data into training and test sets.

- Fitting Logistic Regression and Voting Classifier models to the data.

- Evaluating the models' performance using metrics such as classification reports and ROC-AUC scores.

Intended to be run in a local Python environment (e.g., Google Colab, VS Code using Jupyter extension).

Required libraries:

- pandas

- numpy

- matplotlib.pyplot

- seaborn

- sklearn
"""

import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import VotingClassifier


import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.metrics import classification_report, roc_auc_score, roc_curve

#from google.colab import files     -- jupyter purposes only
#uploaded = files.upload()

df = pd.read_csv("aac_full.csv")
df.head()

"""## Cleaning data to have only numeric values"""

df.categorized_age_outcome.unique()

df.drop(df[df.categorized_age_outcome == 'unknown'].index, inplace=True)  #finding the indexes with Unknown data, drop these rows (inplace - False returns a copy where the removing is done, True changes df itself)

df = pd.get_dummies(df, columns=['categorized_age_outcome'])

# mapping = {
#     'Up to 3 months': 0,
#     '3 months - 1 year': 1,
#     '1 year - 3 years': 2,
#     'More than 3 years': 3}
# df['numerical_categorized_age_outcome'] = df['categorized_age_outcome'].map(mapping)


df.is_adopted.unique()

sns.countplot(x='is_adopted', data=df)
plt.title("Class Distribution")
plt.xlabel("Outcome Type")
plt.ylabel("Count")
plt.xticks(rotation=45)
plt.show()

"""# Logistic Regression

## Divide into target and predictors
"""

y = df.is_adopted  # target
X = df.drop(['is_adopted','animal_id', 'datetime_intake', 'intake_type', 'animal_type_y', 'breed', 'color_y', 'datetime_outcome', 'outcome_subtype', 'outcome_type', 'is_breed_mixed'], axis = 1) # leave all except target, axis=1 means that it's a column

"""## Split the dataset"""

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size = 0.3, random_state=42)

"""## Train the model"""

lr = LogisticRegression()

# train the model on train data
lr.fit(X_train, y_train)


# Predict the target variable based on test data
y_pred_lr = lr.predict(X_test)

"""## Feature importance"""

from sklearn.inspection import permutation_importance

# Permutation Importance
perm_importance = permutation_importance(lr, X_test, y_test, n_repeats=30, random_state=42, n_jobs=-1)
perm_importance_df = pd.DataFrame({
    'Feature': X.columns,
    'Importance Mean': perm_importance.importances_mean,
    'Importance Std': perm_importance.importances_std
})
print("\nPermutation Importance:")
print(perm_importance_df.sort_values(by='Importance Mean', ascending=False))

# Display feature importance using coefficients and odds ratios
coefficients = lr.coef_[0]
odds_ratios = np.exp(coefficients)

feature_importance = pd.DataFrame({
    'Feature': X.columns,
    'Coefficient': coefficients,
    'Odds Ratio': odds_ratios
})
print("\nFeature Importance (Coefficient and Odds Ratio):")
print(feature_importance.sort_values(by='Coefficient', ascending=False))

import shap

# Initialize the SHAP explainer
explainer = shap.Explainer(lr, X_train)

# Compute SHAP values for the test set
shap_values = explainer(X_test)

# Summary plot (feature importance and impact)
shap.summary_plot(shap_values, X_test, plot_type="bar")

"""## Plot the result"""

# Plot the result

# Create a comparison DataFrame
comparison_df = pd.DataFrame({'Actual': y_test, 'Predicted': y_pred_lr})

# Plot the counts of actual vs predicted
plt.figure(figsize=(8, 5))
sns.countplot(data=comparison_df.melt(), x='value', hue='variable')
plt.title('Actual vs Predicted Outcome Counts')
plt.xlabel('Outcome')
plt.ylabel('Count')
plt.legend(title='')
plt.show()

"""## Evaluation"""

print(classification_report(y_test, y_pred_lr))

lr.score(X_test, y_test)

y_prob = lr.predict_proba(X_test)[:, 1]  # Probability of class 1 (positive class)
auc = roc_auc_score(y_test, y_prob)
print(f'ROC-AUC Score: {auc:.4f}')

fpr, tpr, thresholds = roc_curve(y_test, y_prob)

plt.figure(figsize=(8, 6))
plt.plot(fpr, tpr, label=f'ROC Curve (AUC = {auc:.2f})', color='darkorange')
plt.plot([0, 1], [0, 1], linestyle='--', color='gray')  # Diagonal line
plt.xlabel('False Positive Rate')
plt.ylabel('True Positive Rate')
plt.title('ROC Curve')
plt.legend()
plt.grid()
plt.show()

"""# Random Forest"""

# # Search for the best estimator

# from sklearn.model_selection import RandomizedSearchCV
from sklearn.ensemble import RandomForestClassifier

# param_dist = {
#     'n_estimators': [100, 300, 500],
#     'max_depth': [None, 10, 20, 30],
#     'min_samples_split': [2, 5, 10],
#     'min_samples_leaf': [1, 2, 4],
#     'max_features': ['sqrt', 'log2'],
#     'bootstrap': [True, False]
# }

rf = RandomForestClassifier(random_state=42)
# search = RandomizedSearchCV(rf, param_distributions=param_dist, cv=5, n_iter=10, n_jobs=-1)
# search.fit(X_train, y_train)

# best_rf = search.best_estimator_

#print(best_rf)

model_rf = RandomForestClassifier(max_depth=20, min_samples_leaf=4, min_samples_split=5, n_estimators=300, random_state=42, class_weight='balanced')
model_rf.fit(X_train, y_train)

y_pred_rf = model_rf.predict(X_test)

# Plot the result

# Create a comparison DataFrame
comparison_df2 = pd.DataFrame({'Actual': y_test, 'Predicted': y_pred_rf})

# Plot the counts of actual vs predicted
plt.figure(figsize=(8, 5))
sns.countplot(data=comparison_df2.melt(), x='value', hue='variable')
plt.title('Actual vs Predicted Outcome Counts')
plt.xlabel('Outcome')
plt.ylabel('Count')
plt.legend(title='')
plt.show()

model_rf.score(X_test, y_test)

print(classification_report(y_test, y_pred_rf))

"""# Compairing both models"""

from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay

# Logistic Regression
cm_lr = confusion_matrix(y_test, y_pred_lr)
disp_lr = ConfusionMatrixDisplay(confusion_matrix=cm_lr)
disp_lr.plot(cmap='Blues')
plt.title("Confusion Matrix - Logistic Regression")
plt.show()

# Random Forest
cm_rf = confusion_matrix(y_test, y_pred_rf)
disp_rf = ConfusionMatrixDisplay(confusion_matrix=cm_rf)
disp_rf.plot(cmap='Greens')
plt.title("Confusion Matrix - Random Forest")
plt.show()

import seaborn as sns

# Get classification reports as DataFrames
report_lr = pd.DataFrame(classification_report(y_test, y_pred_lr, output_dict=True)).transpose()
report_rf = pd.DataFrame(classification_report(y_test, y_pred_rf, output_dict=True)).transpose()

# Select precision and recall for each class (e.g., '0' and '1')
metrics_lr = report_lr.loc[['0', '1'], ['precision', 'recall']].reset_index().melt(id_vars='index')
metrics_lr['model'] = 'Logistic Regression'

metrics_rf = report_rf.loc[['0', '1'], ['precision', 'recall']].reset_index().melt(id_vars='index')
metrics_rf['model'] = 'Random Forest'

# Combine both reports
metrics_all = pd.concat([metrics_lr, metrics_rf])
metrics_all.rename(columns={'index': 'class', 'variable': 'metric', 'value': 'score'}, inplace=True)

# Plot with Seaborn
plt.figure(figsize=(10, 6))
sns.barplot(data=metrics_all, x='class', y='score', hue='model', palette='Set2', ci=None)

# Add titles and labels
plt.title("Precision & Recall by Class and Model")
plt.xlabel("Class")
plt.ylabel("Score")
plt.ylim(0, 1.05)
plt.legend(title='Model')
plt.show()

"""# XGBoost"""

from xgboost import XGBClassifier

# XGBoost model
xgb = XGBClassifier(
    n_estimators=300,        # Number of trees
    learning_rate=0.05,      # Step size shrinkage
    max_depth=6,             # Max depth of each tree
    subsample=0.8,           # Row sampling
    colsample_bytree=0.8,    # Feature sampling
    random_state=42,
    use_label_encoder=False, # Avoid warning
    eval_metric='logloss'    # For classification
)

# Train
xgb.fit(X_train, y_train)

# Predictions
y_pred = xgb.predict(X_test)
y_proba = xgb.predict_proba(X_test)[:, 1]

# Evaluation
print("Classification Report (XGBoost):")
print(classification_report(y_test, y_pred))
print("ROC-AUC:", roc_auc_score(y_test, y_proba))

# XGBoost
cm_xg = confusion_matrix(y_test, y_pred)
disp_xg = ConfusionMatrixDisplay(confusion_matrix=cm_xg)
disp_xg.plot(cmap='Greens')
plt.title("Confusion Matrix - XGBoost")
plt.show()

"""# Adding ensemble to combine Random Forest and Logistic Regression




"""

# Calibrate probabilities before voting
from sklearn.calibration import CalibratedClassifierCV

rf_cal = CalibratedClassifierCV(rf, method='sigmoid', cv=3)
lr_cal = CalibratedClassifierCV(lr, method='sigmoid', cv=3)


# Weighted soft voting (Give more weight to the stronger model)

VotingClassifier(
    estimators=[('lr', lr), ('rf', rf)],
    voting='soft',
    weights=[1, 3]  # more weight to RF
)

#Stacking instead of voting(Let another model learn how to combine their outputs)

stacking_clf = StackingClassifier(
    estimators=[('lr', lr_cal), ('rf', rf_cal)],
    final_estimator=LogisticRegression(max_iter=1000),
    passthrough=False,  # Only pass predicted probabilities to final estimator
    cv=5
)

# Step 3 — Train stacking model
stacking_clf.fit(X_train, y_train)

# Step 4 — Predictions
y_pred = stacking_clf.predict(X_test)
y_proba = stacking_clf.predict_proba(X_test)[:, 1]

# Step 5 — Evaluation
print("Classification Report (Stacking):")
print(classification_report(y_test, y_pred))
print("ROC-AUC:", roc_auc_score(y_test, y_proba))

"""# Adding ensemble to combine Random Forest and XGBoost



"""

# Calibrate probabilities before voting
from sklearn.calibration import CalibratedClassifierCV

rf_cal = CalibratedClassifierCV(rf, method='sigmoid', cv=3)
xgb_cal = CalibratedClassifierCV(xgb, method='sigmoid', cv=3)


# Weighted soft voting (Give more weight to the stronger model)

VotingClassifier(
    estimators=[('xgb', xgb), ('rf', rf)],
    voting='soft',
    weights=[3, 1]  # more weight to xgb
)

#Stacking instead of voting(Let another model learn how to combine their outputs)

stacking_clf = StackingClassifier(
    estimators=[('xgb', xgb_cal), ('rf', rf_cal)],
    final_estimator=LogisticRegression(max_iter=1000),
    passthrough=False,  # Only pass predicted probabilities to final estimator
    cv=5
)

# Step 3 — Train stacking model
stacking_clf.fit(X_train, y_train)

# Step 4 — Predictions
y_pred = stacking_clf.predict(X_test)
y_proba = stacking_clf.predict_proba(X_test)[:, 1]

# Step 5 — Evaluation
print("Classification Report (Stacking):")
print(classification_report(y_test, y_pred))
print("ROC-AUC:", roc_auc_score(y_test, y_proba))

"""# Adding ensemble to combine Logistic Regression and XGBoost"""

# Calibrate probabilities before voting
from sklearn.calibration import CalibratedClassifierCV

lr_cal = CalibratedClassifierCV(lr, method='sigmoid', cv=3)
xgb_cal = CalibratedClassifierCV(xgb, method='sigmoid', cv=3)


# Weighted soft voting (Give more weight to the stronger model)

VotingClassifier(
    estimators=[('xgb', xgb), ('lr', lr)],
    voting='soft',
    weights=[3, 1]  # more weight to xgb
)

#Stacking instead of voting(Let another model learn how to combine their outputs)

stacking_clf = StackingClassifier(
    estimators=[('xgb', xgb_cal), ('lr', lr_cal)],
    final_estimator=LogisticRegression(max_iter=1000),
    passthrough=False,  # Only pass predicted probabilities to final estimator
    cv=5
)

# Step 3 — Train stacking model
stacking_clf.fit(X_train, y_train)

# Step 4 — Predictions
y_pred = stacking_clf.predict(X_test)
y_proba = stacking_clf.predict_proba(X_test)[:, 1]

# Step 5 — Evaluation
print("Classification Report (Stacking):")
print(classification_report(y_test, y_pred))
print("ROC-AUC:", roc_auc_score(y_test, y_proba))