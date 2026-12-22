#Topic: Multi-Model Benchmarking in a Leakage-Free Clinical Biomarker Pipeline
#Description: Benchmarking Logistic Regression, Random Forest, and Gradient Boosting classifiers inside identical scikit-learn Pipelines (StandardScaler + SelectKBest ANOVA + Classifier) using 3-fold cross-validation. Summarizes mean and standard deviation of accuracy and visualizes the comparison with error bars.
#Application: Comparative clinical AI evaluation, unbiased algorithm selection for biomarker panels, and reproducible ML benchmarking.
#____________________________________________________________________

import pandas as pd
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.model_selection import cross_val_score
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier

clin_pipe_df = pd.DataFrame({
    'IL6_pg_mL': [4.2, 5.1, 3.8, 4.9, 5.5, 4.6, 18.2, 21.0, 19.5, 22.4, 20.1, 21.5],
    'TNF_alpha_pg_mL': [8.1, 8.9, 7.8, 9.2, 8.5, 8.4, 24.5, 26.8, 25.1, 27.9, 26.0, 27.2],
    'CRP_mg_L': [1.2, 1.5, 1.1, 1.4, 1.3, 1.2, 8.5, 9.2, 8.8, 9.5, 9.0, 9.3],
    'Sodium_mmol_L': [139, 141, 138, 140, 142, 139, 140, 139, 141, 138, 140, 141],
    'Albumin_g_dL': [4.2, 4.1, 4.3, 4.2, 4.0, 4.1, 4.1, 4.0, 4.2, 4.1, 4.2, 4.1],
    'High_Inflammation': [0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1]
})

X = clin_pipe_df.drop(columns=['High_Inflammation'])
y = clin_pipe_df['High_Inflammation']

models = {"LogReg": LogisticRegression(max_iter = 1000, random_state = 42),
"RndFrst":RandomForestClassifier(n_estimators = 100, random_state = 42),
"GB": GradientBoostingClassifier(random_state = 42)}

result_list = []
for name, clf in models.items():
    pipe = Pipeline([('scaler', StandardScaler()), ('selector',SelectKBest(score_func = f_classif, k = 3)), ("models", clf)])

    scores = cross_val_score(pipe, X, y, cv = 3, scoring = "accuracy")
    result_list.append({'Model':name, "Mean_Accuracy":scores.mean(), "Std_Accuracy": scores.std()})

result_df = pd.DataFrame(result_list).sort_values(by = "Mean_Accuracy", ascending = False)
print("Cross-Validation Results (cv=3):")
print(result_df.round(3))

plt.figure(figsize = (12,8))

bars = plt.bar(result_df['Model'], result_df['Mean_Accuracy'], yerr=result_df['Std_Accuracy'], capsize = 5, color = 'skyblue', edgecolor = 'blue', width = 0.5)

plt.title('Model Comparison: Mean CV Accuracy (cv=3)', fontsize = 12, fontweight = 'bold')
plt.xlabel('Models', fontsize = 10, fontweight = 'bold')
plt.ylabel('Mean CV Accuracy', fontsize = 10, fontweight = 'bold')
plt.ylim(0, 1.1)
plt.grid(axis='y', linestyle='--', alpha = 0.5)

plt.show()
