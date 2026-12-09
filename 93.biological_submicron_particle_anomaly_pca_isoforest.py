#Topic: Multivariate Submicron Bio-Particle Anomaly Profiling via Isolation Forest & PCA
#Description: Standardizing 5-dimensional biophysical and optical trapping metrics (Size, Refractive Index, Scattering, Biocorona Thickness, Trapping Force),detecting anomalous particles via Isolation Forest, comparing mean profiles of normal vs. anomalous populations, and projecting onto 2D PCA.
#Application: Nanophotonics particle sorting, microplastic vs. extracellular vesicle discrimination, and high-dimensional biophysical anomaly analysis.
#_____________________________________________________________________________________________
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import IsolationForest
from sklearn.decomposition import PCA

bio_particles_df = pd.DataFrame({
    'Size_nm': [110, 115, 112, 118, 120, 260, 265, 258, 262, 270, 540, 85],
    'Refractive_Index': [1.37, 1.37, 1.36, 1.38, 1.37, 1.42, 1.43, 1.41, 1.42, 1.43, 1.60, 1.59],
    'Scattering_au': [15, 16, 14, 17, 16, 48, 50, 47, 49, 51, 110, 95],
    'Corona_nm': [12, 13, 11, 14, 13, 35, 36, 34, 35, 37, 8, 62],
    'Trapping_Force_pN': [2.0, 2.2, 2.1, 2.3, 2.1, 5.4, 5.6, 5.3, 5.5, 5.7, 12.5, 10.8]
})

X = bio_particles_df[['Size_nm','Refractive_Index','Scattering_au','Corona_nm','Trapping_Force_pN']]
X_scaled = StandardScaler().fit_transform(X)

iso_for = IsolationForest(contamination = 0.16, random_state = 42)
bio_particles_df['Particle_Status'] = iso_for.fit_predict(X_scaled)

mean_feat = bio_particles_df.groupby('Particle_Status').mean()
print(f"feature mean for -1 and 1:\n {mean_feat}")


pca =  PCA(n_components = 2, random_state = 42)
X_pca = pca.fit_transform(X_scaled)

plt.scatter(X_pca[:, 0], X_pca[:, 1], c = bio_particles_df['Particle_Status'], cmap = 'coolwarm', s = 50, alpha = 0.6, edgecolors='gray', marker = 'D' )
plt.title('Biological Submicron Particle Anomaly Profiling PCA')
plt.xlabel('PC1')
plt.ylabel('PC2')
plt.grid(True, linestyle = '--')

plt.show()
