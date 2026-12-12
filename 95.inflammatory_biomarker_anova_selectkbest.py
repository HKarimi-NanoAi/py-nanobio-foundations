#Topic: Univariate Biomarker Feature Selection via ANOVA F-Test (SelectKBest)
#Description: Evaluating inflammatory and routine blood biomarkers against clinical inflammation status using ANOVA F-values and p-values, selecting the top K=3 discriminative biomarkers via SelectKBest, and plotting ranked F-Scores.
#Application: Clinical biomarker discovery, statistical feature ranking and immunology/inflammation panel optimization.
#________________________________________________________________________________

import pandas as pd
import matplotlib.pyplot as plt
from sklearn.feature_selection import SelectKBest, f_classif

biomarker_study_df = pd.DataFrame({
'IL6_pg_mL': [4.2, 5.1, 3.8, 4.9, 5.5, 18.2, 21.0, 19.5, 22.4, 20.1],
'TNF_alpha_pg_mL': [8.1, 8.9, 7.8, 9.2, 8.5, 24.5, 26.8, 25.1, 27.9, 26.0],
'CRP_mg_L': [1.2, 1.5, 1.1, 1.4, 1.3, 8.5, 9.2, 8.8, 9.5, 9.0],
'Sodium_mmol_L': [139, 141, 138, 140, 142, 140, 139, 141, 138, 140],
'Albumin_g_dL': [4.2, 4.1, 4.3, 4.2, 4.0, 4.1, 4.0, 4.2, 4.1, 4.2],
'High_Inflammation': [0, 0, 0, 0, 0, 1, 1, 1, 1, 1]
})

X = biomarker_study_df.drop(columns=['High_Inflammation'])
y = biomarker_study_df['High_Inflammation']

selector = SelectKBest(score_func = f_classif, k = 3)
selected_best = selector.fit_transform(X, y)

selected_cols = X.columns[selector.get_support()]

scores_df = pd.DataFrame({'Feature':X.columns,
'F-Score':selector.scores_,
'P-Value':selector.pvalues_}).sort_values(by='F-Score')

print(f'Top Selected Features: {list(selected_cols)}')
print(scores_df)


plt.figure(figsize = (12,8))
bars = plt.barh(scores_df['Feature'], scores_df['F-Score'], color = 'steelblue', edgecolor = 'gray', height = 0.6)
plt.title('Feature Importance based on F-Score', fontsize=14, fontweight='bold')
plt.xlabel('F-Score', fontsize = 12, fontweight = 'bold')
plt.ylabel('Biomarkers', fontsize = 12, fontweight = 'bold')

plt.grid(axis = 'x', linestyle = '--', alpha = 0.6)
plt.tight_layout()

plt.show()
