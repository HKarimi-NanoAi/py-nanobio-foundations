#Topic: Embedded Biomarker Feature Selection via Random Forest (SelectFromModel)
#Description: Training a Random Forest classifier on inflammatory and routine blood biomarkers, automatically selecting high-importance features above the mean threshold via SelectFromModel, and visualizing Gini feature importances.
#Application: Non-linear biomarker panel selection, clinical inflammation diagnostics, and embedded machine learning feature filtering.
#__________________________________________________________
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import SelectFromModel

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

selector = SelectFromModel(estimator = RandomForestClassifier(n_estimators = 100, random_state = 42), threshold = 'mean')
selector.fit(X,y)
selected_features = X.columns[selector.get_support()]
print(f"selected features:{list(selected_features)}")

rf = RandomForestClassifier(n_estimators = 100, random_state = 42)
rf.fit(X,y)


impo_df = pd.DataFrame({'Feature': X.columns, 
                        "Importance": rf.feature_importances_}).sort_values(by='Importance')
print(f"Feature Importances:\n{impo_df}")


plt.figure(figsize = (12,8))
bars = plt.barh(impo_df['Feature'], impo_df['Importance'], color = 'steelblue', edgecolor = 'gray', height = 0.6)

plt.title('Clinical Microplastic Inflammation RandomForest Feature Selection', fontsize=14, fontweight='bold')
plt.xlabel('Importance', fontsize = 12, fontweight = 'bold')
plt.ylabel('Feature', fontsize = 12, fontweight = 'bold')


plt.grid(axis = 'x', linestyle = '--', alpha = 0.6)
plt.tight_layout()
plt.show()
