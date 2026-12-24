#Topic: Noisy Clinical Biomarker Benchmarking via StratifiedKFold & Confusion Matrix
#Description: Generating synthetic overlapping/noisy inflammatory biomarker data, benchmarking Logistic Regression, Random Forest, and Gradient Boosting inside leakage-free Pipelines (StandardScaler + SelectKBest ANOVA) using 5-fold StratifiedKFold CV, selecting the best pipeline, evaluating it on a stratified hold-out test set, and visualizing the confusion matrix.
#Application: Realistic clinical ML stress-testing under biological noise, unbiased model selection, and diagnostic error analysis (FP/FN).
#_____________________________________________________________________________________________________

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import ConfusionMatrixDisplay, classification_report, confusion_matrix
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

result_list = []

models = {'LogReg': LogisticRegression(max_iter = 1000, random_state = 42),
          'RF': RandomForestClassifier(n_estimators = 100, random_state = 42),
          'GB': GradientBoostingClassifier(random_state = 42)}
skf = StratifiedKFold(n_splits = 5, shuffle = True, random_state = 42)

for name, clf in models.items():
    pipe = Pipeline([('scaler', StandardScaler()),
                     ('selector', SelectKBest(score_func = f_classif, k = 3)),
                     ('model', clf)])
    scores = cross_val_score(pipe, X, y, cv = skf, scoring = 'accuracy')

    result_list.append({'model': name, 'Mean_Accuracy':scores.mean(), 'Std_Accuracy':scores.std()})
    print(f'{name} Mean Accuracy {scores.mean()}\n{name} Std Mean Accuracy {scores.std()}')

result_df = pd.DataFrame(result_list).sort_values(by = 'Mean_Accuracy', ascending = False)
print(result_df)

best_name = result_df.loc[result_df['Mean_Accuracy'].idxmax(), 'model']
best_score = result_df['Mean_Accuracy'].max()

print(f'Best Pipeline: {best_name, best_score}')

best_pipe = Pipeline([('scaler', StandardScaler()),
                      ('selector', SelectKBest(score_func = f_classif, k = 3)),
                      ('model', models[best_name])])

x_train, x_test, y_train, y_test = train_test_split(X, y, test_size = 0.3, stratify = y, random_state = 42)
print(f"\nTrain size: {x_train.shape[0]}, Test size: {x_test.shape[0]}")

best_pipe.fit(x_train, y_train)
y_pred = best_pipe.predict(x_test)

print(f'Best Pipeline Prediction: {y_pred}')

cm = confusion_matrix(y_test, y_pred)
print(f'Confusion Matrix \n{cm}')
print(f"Classification Report\n {classification_report(y_test, y_pred, target_names = ['Low Inflammation', 'High Inflammation'])}")

fig, ax =  plt.subplots(figsize = (8,6))
ConfusionMatrixDisplay.from_predictions(y_test, y_pred, display_labels = ['Low', 'High'], cmap = 'Blues', ax = ax)
ax.set_title(f'Confusion Matrix ({best_name})', fontsize = 13, fontweight = 'bold')
plt.tight_layout()
plt.show()

    
