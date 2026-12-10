#Topic: Clinical Biomarker Feature Selection & Multicollinearity Filtering
#Description: Removing low-variance features via VarianceThreshold, computing the Pearson correlation matrix across microplastic blood levels and inflammatory/lipid biomarkers, automatically dropping highly collinear features (|r| > 0.95), and visualizing the heatmap.
#Application: Clinical biomarker dimensionality reduction, multicollinearity mitigation, and tabular medical data preprocessing.
#___________________________________________________________________________________________

import pandas as pd
import numpy as np
from sklearn.feature_selection import VarianceThreshold
import matplotlib.pyplot as plt

clinical_mp_df = pd.DataFrame({
    'MP_Blood_Conc': [1.2, 2.5, 3.8, 5.1, 6.4, 7.9, 9.2, 10.5],
    'MP_Mass_Estimate': [2.4, 5.0, 7.6, 10.2, 12.8, 15.8, 18.4, 21.0],
    'IL6_Inflammation': [4.1, 6.5, 9.0, 12.2, 15.0, 18.5, 21.2, 24.8],
    'LDL_Cholesterol': [95, 110, 102, 135, 128, 155, 148, 172],
    'HDL_Cholesterol': [58, 55, 56, 48, 50, 44, 45, 40]
})

selector = VarianceThreshold(threshold = 0.01)
X_selected = selector.fit_transform(clinical_mp_df)
kept_columns = clinical_mp_df.columns[selector.get_support()]
print("Selected Features:", list(kept_columns))

corr_matrix = clinical_mp_df.corr()
print(corr_matrix)

upper_tri = corr_matrix.where(np.triu(np.ones(corr_matrix.shape), k=1).astype(bool))
to_drop = [col for col in upper_tri.columns if any(upper_tri[col].abs() > 0.95)]

print("Removed columns", to_drop)
clinical_mp_df_reduced = clinical_mp_df.drop(columns = to_drop)

plt.figure(figsize=(10, 8))
im = plt.imshow(corr_matrix, cmap='coolwarm', vmin=-1, vmax=1)
cbar = plt.colorbar(im)
cbar.set_label('Pearson Correlation Coefficient', fontsize=11)
plt.xticks(ticks=np.arange(len(corr_matrix.columns)), labels=corr_matrix.columns, rotation=45, ha='right', fontsize=10)
plt.yticks(ticks=np.arange(len(corr_matrix.index)), labels=corr_matrix.index, fontsize=10)
plt.title('Pearson Correlation Matrix', fontsize=14, pad=15)
plt.tight_layout()  
plt.show()
