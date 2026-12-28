#Topic: Clinical Decision Threshold Tuning & Sensitivity/FPR Trade-off Analysis
#Description: Splitting noisy inflammatory biomarker data into train/hold-out test sets first, benchmarking Logistic Regression, Gradient Boosting, and Random Forest inside leakage-free Pipelines via 5-fold 
#StratifiedKFold CV on the training set only, and evaluating how lowering the decision threshold (0.5 -> 0.3) shifts Recall (Sensitivity) and False Positives (FPR) on the unseen test set.
#Application: Clinical screening optimization, cost-sensitive diagnostic decision thresholds, and strict zero-leakage model evaluation.
#_______________________________________________________________________________________________

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import ConfusionMatrixDisplay, classification_report, confusion_matrix, RocCurveDisplay, roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_score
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

models = {'LogReg': LogisticRegression(max_iter = 1000, random_state = 42),
          'GB': GradientBoostingClassifier(random_state = 42),
          'RF': RandomForestClassifier(n_estimators = 100, random_state = 42)}

skf = StratifiedKFold(n_splits = 5, shuffle = True, random_state = 42)

benchmark_list = []

for name, clf in models.items():
    pipe = Pipeline([('Scaler', StandardScaler()),
                     ('Selector', SelectKBest(score_func = f_classif, k = 3)),
                     ('Models', clf)])
    scores = cross_val_score(pipe, X_train, y_train, cv = skf, scoring = 'accuracy')
    benchmark_list.append({'Model': name, 'Mean_Accuracy': scores.mean(), 'STD_mean': scores.std()})

benchmark_df = pd.DataFrame(benchmark_list).sort_values(by = "Mean_Accuracy", ascending  = False)
print(benchmark_df)

best_name = benchmark_df.loc[benchmark_df['Mean_Accuracy'].idxmax(), 'Model']
print(f'Best model {best_name}')

best_pipe = Pipeline([('Scaler', StandardScaler()),
                     ('Selector', SelectKBest(score_func = f_classif, k = 3)),
                     ('Models', models[best_name])])

best_pipe.fit(X_train, y_train)
y_pre = best_pipe.predict(X_test)
y_proba = best_pipe.predict_proba(X_test)[:,1]

def metrics_at_threshold(threshold):
    y_pred_t = (y_proba >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_test, y_pred_t).ravel()
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    fpr = fp / (fp + tn) if (fp + tn) > 0 else 0.0
    return tp, fp, fn, tn, recall, fpr

results = {}
for thr in [0.5, 0.3]:
    tp, fp, fn, tn, recall, fpr = metrics_at_threshold(thr)
    results[thr] = dict(TP = tp, FP = fp, FN = fn, TN = tn, Recall = recall, FPR = fpr)
    print(f"\nThreshold = {thr:.1f}")
    print(f"  TP={tp}, FP={fp}, FN={fn}, TN={tn}")
    print(f"  Recall (Sensitivity) = {recall:.3f}, FPR = {fpr:.3f}")

r05, r03 = results[0.5], results[0.3]
delta_recall = r03['Recall'] - r05['Recall']
delta_fp = r03['FP'] - r05['FP']

print(f"Summary: from 0.5 to 0.3\n"
    f"Recall shift {delta_recall:+.3f} ( from {r05['Recall']:.3f} to {r03['Recall']:.3f}) and "
    f"False Positive shift {delta_fp:+d} (from {r05['FP']} to {r03['FP']}).")
