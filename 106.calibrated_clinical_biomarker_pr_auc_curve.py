#Topic: Probability Calibration & Precision-Recall Curve (PR-AUC) Evaluation
#Description: Wrapping a leakage-free clinical biomarker Pipeline (StandardScaler + SelectKBest ANOVA + LogisticRegression) inside CalibratedClassifierCV using sigmoid (Platt) scaling with 3-fold CV. Evaluates calibrated 
#probabilities on a hold-out test set using both ROC-AUC and PR-AUC (Average Precision), and plots the Precision-Recall curve against the positive-rate baseline.
#Application: Trustworthy clinical risk probability estimation, imbalanced diagnostic biomarker evaluation, and calibrated medical AI.
#_________________________________________________________________________________________________

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import ( PrecisionRecallDisplay, average_precision_score, roc_auc_score)
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

rng = np.random.default_rng(42)
n = 40

noisy_clin_df = pd.DataFrame({
    'IL6_pg_mL': np.concatenate([rng.normal(6.5, 2.2, n // 2), rng.normal(15.5, 4.0, n // 2)]),
    'TNF_alpha_pg_mL': np.concatenate([rng.normal(10.0, 2.5, n // 2), rng.normal(21.0, 5.0, n // 2)]),
    'CRP_mg_L': np.concatenate([rng.normal(2.2, 1.0, n // 2), rng.normal(7.0, 2.5, n // 2)]),
    'Sodium_mmol_L': rng.normal(140, 2.0, n),
    'Albumin_g_dL': rng.normal(4.1, 0.3, n),
    'High_Inflammation': np.array([0] * (n // 2) + [1] * (n // 2)),
})

X = noisy_clin_df.drop(columns=['High_Inflammation'])
y = noisy_clin_df['High_Inflammation']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size = 0.3, stratify = y, random_state = 42)


base_pipe = Pipeline([('Scaler', StandardScaler()),
                 ('Selector', SelectKBest(score_func = f_classif, k = 3)),
                 ('model', LogisticRegression(max_iter = 1000, random_state = 42))])

calibrated_pipe = CalibratedClassifierCV(estimator = base_pipe, method = 'sigmoid', cv = 3)

calibrated_pipe.fit(X_train, y_train)
y_proba = calibrated_pipe.predict_proba(X_test)[:,1]

ap = average_precision_score(y_test, y_proba)
roc_auc = roc_auc_score(y_test, y_proba)
print(f'PR-AUC {ap:.3f}')
print(f'ROC-AUC {roc_auc:.3f}')


fig, ax = plt.subplots(figsize=(7, 6))

PrecisionRecallDisplay.from_predictions(y_test, y_proba, name = f'Calibrated LogReg', color = 'darkorange', ax = ax)
ax.axhline(y = y_test.mean(), linestyle = '--', color = 'gray', label = f'Baseline (positive rate = {y_test.mean():.2f})')
ax.set_title('Precision-Recall Curve — Calibrated Clinical Biomarker Classifier\n' f'CalibratedClassifierCV (sigmoid, cv=3) | ROC-AUC = {roc_auc:.3f}',
fontsize = 12, fontweight = 'bold')
ax.set_xlabel('Recall (Sensitivity)', fontsize = 12, fontweight = 'bold')
ax.set_ylabel('Precision (Positive Predictive Value)', fontsize = 12, fontweight = 'bold')
ax.legend(loc = 'lower left', fontsize = 10)
ax.grid(True, linestyle = '--', alpha = 0.4)
plt.tight_layout()
plt.show()
