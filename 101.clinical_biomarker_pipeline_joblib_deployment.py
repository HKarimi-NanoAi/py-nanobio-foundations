#Topic: End-to-End Clinical Biomarker Pipeline Serialization & Inference (MLOps)
#Description: Fitting a unified scikit-learn Pipeline (StandardScaler + SelectKBest ANOVA + RandomForestClassifier), serializing the complete pipeline artifact with joblib, reloading it for production inference, and predicting classes and probabilities for unseen patient biomarker samples.
#Application: Production clinical AI deployment, automated diagnostic inference and reproducible MLOps artifact management.
#_______________________________________________________________________________________________
import joblib
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.ensemble import RandomForestClassifier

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


pipe = Pipeline([("scaler",StandardScaler()),
                 ("selector", SelectKBest(score_func = f_classif, k = 3)),
                 ("model", RandomForestClassifier(n_estimators= 100, random_state = 42))])

fitted_pipe = pipe.fit(X, y)
joblib.dump(pipe, 'clin_inflammation_pipe.joblib')
loaded_file = joblib.load('clin_inflammation_pipe.joblib')
print("Pipeline file loaded SUCCESSFULLY")

new_samples = pd.DataFrame({
    'IL6_pg_mL':        [6.0, 19.0],  
    'TNF_alpha_pg_mL':  [9.0, 26.0],
    'CRP_mg_L':         [1.4,  9.0],
    'Sodium_mmol_L':    [140, 139],
    'Albumin_g_dL':     [4.2, 4.1]
})

prediction = loaded_file.predict(new_samples)
print("Prediction",prediction)

pre_prob = loaded_file.predict_proba(new_samples)
print("Prediction Probability\n",pre_prob)
