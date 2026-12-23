#Topic: Automated Best-Model Pipeline Selection, Serialization & Inference
#Description: Benchmarking Random Forest, Logistic Regression, and Gradient Boosting inside leakage-free Pipelines (StandardScaler + SelectKBest ANOVA), automatically selecting the top-performing model via 3-fold CV accuracy, refitting it on the full dataset, persisting the artifact using pathlib and joblib, and running inference on an unseen clinical sample.
#Application: End-to-end AutoML workflows, production MLOps artifact management, and automated clinical biomarker diagnostic deployment.
#_____________________________________________________________________

import joblib
from pathlib import Path
import pandas as pd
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

models = {'Rf': RandomForestClassifier(n_estimators = 100, random_state = 42),
          'LogReg':LogisticRegression(max_iter = 1000, random_state = 42),
          'GB': GradientBoostingClassifier(random_state = 42)}

result_list = []
for name, clf in models.items():
    pipe = Pipeline([("scaler", StandardScaler()),
                    ('selector', SelectKBest(score_func = f_classif, k = 3)),
                    ("model", clf)])
    
    scores = cross_val_score(pipe, X, y, cv = 3, scoring = "accuracy")
    result_list.append({'Model':name, "Mean_Accuracy":scores.mean()})

     
    print(f"'{name}' Mean Accuracy: {scores.mean()}")

result_df = pd.DataFrame(result_list).sort_values(by = "Mean_Accuracy", ascending = False)
    
best_name = result_df.loc[result_df['Mean_Accuracy'].idxmax(), 'Model']
best_score = result_df['Mean_Accuracy'].max()

print(f"Best Model: {best_name}")
print(f"Best Mean Accuracy: {best_score:.3f}")
print(f"Best Model: {best_name}  (Mean Accuracy = {best_score:.3f})")


best_pipe = Pipeline([("scaler", StandardScaler()),
    ('selector', SelectKBest(score_func=f_classif, k=3)),
    ("model", models[best_name])])

best_pipe.fit(X,y)

output_dir = Path(r'(file address)')    # copy the address
output_dir.mkdir(parents = True, exist_ok = True)
model_path = output_dir / 'best_clin_pipeline.joblib'

joblib.dump(best_pipe, model_path)
print("This Pipeline saved successfully")

loaded_best_pipe = joblib.load(model_path)
print("The pipeline loaded successfully")

new_sample = pd.DataFrame([[5.0, 8.5, 1.3, 140, 4.1]], columns = X.columns)
prediction = loaded_best_pipe.predict(new_sample)
pre_pro = loaded_best_pipe.predict_proba(new_sample)

print(f"Prediction: {prediction}")
print(f"Probability: {pre_pro}")
