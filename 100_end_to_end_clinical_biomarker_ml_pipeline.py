#Topic: End-to-End Leakage-Free Clinical Biomarker ML Pipeline (Milestone 100)
#Description: Combining feature standardization (StandardScaler), univariate ANOVA feature selection (SelectKBest), and Random Forest classification inside a unified scikit-learn Pipeline. Evaluates unbiased 3-fold CV accuracy and extracts final selected biomarkers alongside their ranked F-scores directly from the fitted pipeline.
#Application: Production-ready clinical AI, reproducible biomarker discovery and leakage-free biomedical machine learning workflows.
#____________________________________________________________________________________________

import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import cross_val_score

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


full_pipe = Pipeline ([("Scaler", StandardScaler()),
                       ("Selector", SelectKBest(score_func = f_classif, k = 3)),
                       ("Model", RandomForestClassifier(n_estimators = 100, random_state = 42))])

cross_val = cross_val_score(full_pipe, X, y, cv = 3, scoring = "accuracy")
print(f"Full Pipeline Mean Accuracy {cross_val.mean():3f}")


fitted_pipe = full_pipe.fit(X, y)
feature_name = fitted_pipe.named_steps["Selector"].get_support()
selected_features = X.columns[feature_name]
print(f"Selected Features: {selected_features}")


scores_df = pd.DataFrame({"Feature":X.columns, "F_score":full_pipe.named_steps['Selector'].scores_}).sort_values(by = 'F_score', ascending = False)

print(f"Pipeline Feature Scores (descending):\n{scores_df}")
