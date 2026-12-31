#Topic: Imbalanced Clinical Biomarker GridSearchCV & PR-AUC Optimization
#Description: Generating a realistic imbalanced and overlapping clinical biomarker dataset (30% positive class), tuning SelectKBest (k) and class-balanced Logistic Regression (C) inside a leakage-free 
#Pipeline via GridSearchCV optimizing Average Precision (PR-AUC) and visualizing both the Precision-Recall curve and Confusion Matrix.
#Application: Imbalanced medical diagnostics, hyperparameter tuning without data leakage, and clinical model performance visualization.
#_________________________________________________________________________________________-
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    PrecisionRecallDisplay,
    average_precision_score,
    classification_report,
    roc_auc_score,
)
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

rng = np.random.default_rng(42)
n_neg, n_pos = 126, 54 # unbalanced +class

real_clin_df = pd.DataFrame({
    'IL6_pg_mL': np.concatenate([rng.normal(8.0, 3.8, n_neg), rng.normal(12.2, 4.5, n_pos)]),
    'TNF_alpha_pg_mL': np.concatenate([rng.normal(12.0, 4.5, n_neg), rng.normal(16.8, 5.2, n_pos)]),
    'CRP_mg_L': np.concatenate([rng.normal(3.5, 2.2, n_neg), rng.normal(6.0, 2.8, n_pos)]),
    'Oxidative_Stress': np.concatenate([rng.normal(2.1, 1.0, n_neg), rng.normal(2.9, 1.2, n_pos)]),
    'Sodium_mmol_L': rng.normal(140, 2.5, n_neg + n_pos),
    'Albumin_g_dL': rng.normal(4.1, 0.35, n_neg + n_pos),
    'High_Inflammation': np.array([0] * n_neg + [1] * n_pos),
})

X = real_clin_df.drop(columns=['High_Inflammation'])
y = real_clin_df['High_Inflammation']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size = 0.25, stratify = y, random_state = 42)

pipe = Pipeline([('scaler', StandardScaler()),
                 ('selector', SelectKBest(score_func = f_classif, k = 3)),
                 ('model',LogisticRegression(class_weight = 'balanced', max_iter = 1000, random_state = 42))])

param_grid = {'selector__k': [2, 3, 4, 6], 'model__C': [0.01, 0.1, 1.0, 10.0]}
grid = GridSearchCV(estimator = pipe, param_grid = param_grid, cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42), scoring = 'average_precision', n_jobs = -1)

grid.fit(X_train, y_train)
print("Best Parameters", grid.best_params_)
print(f'Best CV PR-AUC: {grid.best_score_:.3f}')

y_proba = grid.predict_proba(X_test)[:,1]
y_pred = grid.predict(X_test)
ap = average_precision_score(y_test, y_proba)

print(f"ROC-AUC: {roc_auc_score(y_test, y_proba)}")

print(f"Average Precision Score: {ap}")

print(f'Classification Report: {classification_report(y_test, y_pred, target_names = ['Low Inflammation', 'High Inflammation'])}')

fig, axes = plt.subplots(1, 2, figsize = (14,6))
PrecisionRecallDisplay.from_predictions(y_test, y_proba, name = 'Best LogReg', color = 'red', ax = axes[0])

axes[0].axhline(y = y_test.mean(), linestyle = ':', color = 'gray', label = f'Baseline (positive rate = {y_test.mean():.2f})')
axes[0].set_title('Precision-Recall Curve', fontsize = 13, fontweight = 'bold')
axes[0].set_xlabel('Recall (Sensitivity)', fontsize = 11, fontweight = 'bold')
axes[0].set_ylabel('Precision (PPV)', fontsize = 11, fontweight = 'bold')
axes[0].legend(loc = 'lower left', fontsize = 9)
axes[0].grid(True, linestyle = '--', alpha = 0.4)

ConfusionMatrixDisplay.from_predictions(y_test, y_pred, display_labels = ['Low', 'High'], cmap = 'Blues', ax = axes[1])
axes[1].set_title('Confusion Matrix (threshold = 0.5)', fontsize = 13, fontweight = 'bold')


fig.suptitle(f'Clinical Biomarker Classifier — GridSearchCV LogReg', fontsize = 13, fontweight = 'bold', y = 1.02)

plt.tight_layout()
plt.show()

