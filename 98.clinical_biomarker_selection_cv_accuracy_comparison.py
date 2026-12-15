#Topic: Cross-Validation Accuracy Benchmarking Before & After Feature Selection
#Description: Selecting the top 3 inflammatory biomarkers via ANOVA F-test (SelectKBest) and comparing 3-fold cross-validation accuracy of a Random Forest classifier trained on all features versus the reduced biomarker panel.
#Application: Diagnostic biomarker panel parsimony, model generalization validation, and clinical assay cost optimization.
#_______________________________________________________________________________________________________
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import SelectKBest, f_classif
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


selector = SelectKBest(score_func = f_classif, k =3)
X_selected = selector.fit_transform(X, y)
selected_features = X.columns[selector.get_support()]
print(f"Selected features : {selected_features}")

model = RandomForestClassifier(n_estimators = 100, random_state = 42)
cv_score_all = cross_val_score(model, X, y, cv = 3, scoring = "accuracy")
cv_score_select = cross_val_score(model, X_selected, y, cv = 3, scoring = "accuracy")

all_mean = cv_score_all.mean()
sel_mean = cv_score_select.mean()

print(f"All Mean Accuracy : {all_mean:.3f}")
print(f"Selected Mean Accuracy : {sel_mean:.3f}")

plt.figure(figsize = (12,8))
plt.bar(['All Features', 'Top-3 Selected'], [all_mean, sel_mean], color = ['skyblue', '#2ecc71'], edgecolor = 'black', width = 0.5)
plt.title('Comparison of Mean CV Accuracy:\nAll Features vs Top-3 Selected', fontsize = 12, fontweight = "bold")
plt.ylabel("Mean CV Accuracy", fontsize = 10, fontweight = 'bold')
plt.ylim(0, 1.1)
plt.grid(axis = 'y', linestyle = ":", alpha = 0.6)
plt.tight_layout()
plt.show()
