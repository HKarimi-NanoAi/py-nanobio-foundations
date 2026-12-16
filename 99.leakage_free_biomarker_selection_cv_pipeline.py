#Topic: Leakage-Free Clinical Biomarker Selection & Classification Pipeline
#Description: Encapsulating univariate ANOVA feature selection (SelectKBest) and Random Forest classification inside a scikit-learn Pipeline to prevent data leakage during 3-fold cross-validation, followed by extracting the final selected inflammatory biomarkers.
#Application: Methodologically rigorous clinical ML pipelines, data leakage prevention in biomarker discovery, and reproducible medical AI.
#____________________________________________________________________________________________________________________________________

import pandas as pd
from sklearn.pipeline import Pipeline
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import cross_val_score

clin_cv_df = pd.DataFrame({
    'IL6_pg_mL': [4.2, 5.1, 3.8, 4.9, 5.5, 4.6, 18.2, 21.0, 19.5, 22.4, 20.1, 21.5],
    'TNF_alpha_pg_mL': [8.1, 8.9, 7.8, 9.2, 8.5, 8.4, 24.5, 26.8, 25.1, 27.9, 26.0, 27.2],
    'CRP_mg_L': [1.2, 1.5, 1.1, 1.4, 1.3, 1.2, 8.5, 9.2, 8.8, 9.5, 9.0, 9.3],
    'Sodium_mmol_L': [139, 141, 138, 140, 142, 139, 140, 139, 141, 138, 140, 141],
    'Albumin_g_dL': [4.2, 4.1, 4.3, 4.2, 4.0, 4.1, 4.1, 4.0, 4.2, 4.1, 4.2, 4.1],
    'High_Inflammation': [0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1]
})

X = clin_cv_df.drop(columns=['High_Inflammation'])
y = clin_cv_df['High_Inflammation']

pipe = Pipeline([("Features", SelectKBest(score_func = f_classif, k = 3)),
                 ("classifier", RandomForestClassifier(n_estimators = 100, random_state = 42))])


scores = cross_val_score(pipe, X, y, cv = 3, scoring = "accuracy")

fitted_pipe = pipe.fit(X,y)
feature_bl = pipe.named_steps["Features"].get_support()
selected_features = X.columns[feature_bl]

print(f"Pipeline Mean Accuracy: {scores.mean():.3f}")
print(f"Selected feature names: {list(selected_features)}")
