#Topic: Recursive Feature Elimination (RFE) for Nanodrug Therapy Biomarkers
#Description: Applying Recursive Feature Elimination (RFE) paired with a Random Forest classifier to iteratively prune non-informative variables, isolate the top 3 predictive biomarkers of nanodrug therapeutic response, and visualize feature rankings.
#Application: Preclinical nanomedicine response prediction, wrapper-based biomarker panel optimization, and clinical feature ranking.
#___________________________________________________________________________________


import pandas as pd
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import RFE

therapy_biomarkers_df = pd.DataFrame({
    'Tumor_Uptake_pct': [15, 18, 14, 16, 17, 78, 82, 80, 85, 79],
    'Apoptosis_Index': [8, 10, 7, 9, 9, 68, 72, 70, 75, 69],
    'ROS_Fold_Change': [1.1, 1.2, 1.0, 1.15, 1.2, 4.5, 4.8, 4.6, 5.0, 4.7],
    'Baseline_Platelets': [240, 255, 230, 250, 245, 248, 235, 260, 242, 252],
    'Sample_Temp_C': [22.0, 22.1, 21.9, 22.0, 22.1, 22.0, 21.9, 22.1, 22.0, 22.0],
    'Good_Response': [0, 0, 0, 0, 0, 1, 1, 1, 1, 1]
})

X = therapy_biomarkers_df.drop(columns=['Good_Response'])
y = therapy_biomarkers_df['Good_Response']

estimator = RandomForestClassifier(n_estimators = 100, random_state = 42)
rfe = RFE(estimator = estimator, n_features_to_select = 3)
X_rfe = rfe.fit_transform(X,y)

selected_cols = X.columns[rfe.support_]
ranking_df = pd.DataFrame({"Feature":X.columns,
                           "Ranking":rfe.ranking_}).sort_values(by='Ranking', ascending=True)

print(f"selected Features: {list(selected_cols)}")
print(ranking_df)


plt.figure(figsize = (12,8))
bars = plt.barh(ranking_df['Feature'], ranking_df['Ranking'], color = 'skyblue', edgecolor = 'black', height = 0.6)

plt.title('Preclinical Nanodrug Biomarker Selection RFE', fontsize=14, fontweight='bold')
plt.xlabel('RFE Ranking (1 = Best)', fontsize = 9, fontweight = 'bold')
plt.ylabel('Feature', fontsize = 9, fontweight = 'bold')

plt.grid(axis = 'x', linestyle = ':', alpha = 0.3)
plt.tight_layout()
plt.show()
