#Topic: Dual Anomaly Detection on Microplastic Biocorona via LOF & Isolation Forest
#Description: Standardizing microplastic biocorona physicochemical metrics (Hydrodynamic Diameter, Corona Thickness, Zeta Potential Shift), applying global tree-based Isolation Forest and local density-based Local Outlier Factor (LOF) to detect anomalous corona formations, and visualizing local density outliers.
#Application: Nanotoxicology, environmental/clinical microplastic profiling and multi-algorithm anomaly detection in biological fluids.
#________________________________________________________________________________________________________________


import pandas as pd
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import IsolationForest
from sklearn.neighbors import LocalOutlierFactor

biocorona_df = pd.DataFrame({
    'Hydro_Diameter_nm': [140, 145, 138, 142, 148, 320, 330, 315, 325, 335, 210, 520],
    'Corona_Thickness_nm': [18, 20, 17, 19, 21, 42, 45, 40, 44, 46, 65, 12],
    'Zeta_Shift_mV': [12.1, 12.5, 11.8, 12.3, 12.8, 24.0, 25.2, 23.5, 24.8, 25.5, 5.2, 38.0]
})

X = biocorona_df[['Hydro_Diameter_nm','Corona_Thickness_nm','Zeta_Shift_mV']]
X_scaled = StandardScaler().fit_transform(X)

iso_for = IsolationForest(contamination = 0.16, random_state = 42)
biocorona_df['IsoForest_Label'] = iso_for.fit_predict(X_scaled)

lof = LocalOutlierFactor(n_neighbors = 4, contamination = 0.16)
biocorona_df['LOF_Label'] = lof.fit_predict(X_scaled)

print(biocorona_df)


plt.scatter(biocorona_df['Hydro_Diameter_nm'], biocorona_df['Corona_Thickness_nm'], c = biocorona_df['LOF_Label'], cmap = 'coolwarm', s = 60, alpha = 0.8, edgecolors='red', marker = 'v' )
plt.title('Biocorona Microplastic Dual Anomaly Detection LOF-IsoForest')
plt.xlabel('Hydro Diameter(nm)')
plt.ylabel('Corona Thickness (nm)')
plt.grid(True, linestyle = ':')

plt.show()
