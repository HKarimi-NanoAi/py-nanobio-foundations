#Topic: Nanodrug Cellular Response Clustering & Automated Phenotypic Profiling
#Description: Standardizing 4-dimensional nanodrug cellular response metrics (Drug Uptake, ROS, Mitochondrial Potential, Apoptosis), clustering with K-Means (K=3), validating via Silhouette Score, automatically identifying clusters with extreme apoptosis and mitochondrial potential using idxmax/idxmin, and visualizing clusters via 2D PCA.
#Application: Nanomedicine cytotoxicity profiling, automated phenotypic screening and computational toxicology.

#___________________________________________________________________
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score

nanodrug_response_df = pd.DataFrame({
    'Drug_Uptake_au': [18, 20, 17, 130, 135, 128, 250, 258, 245, 19, 132, 252],
    'ROS_Level_RFU': [25, 28, 24, 115, 120, 112, 210, 218, 205, 26, 118, 212],
    'Mito_Potential_mV': [-140, -138, -142, -95, -92, -98, -45, -42, -48, -139, -94, -44],
    'Apoptosis_pct': [6, 7, 5, 42, 45, 40, 84, 88, 82, 6, 43, 85]
})

X = nanodrug_response_df[['Drug_Uptake_au','ROS_Level_RFU','Mito_Potential_mV','Apoptosis_pct']]
X_scaled = StandardScaler().fit_transform(X)

km = KMeans(n_clusters = 3, random_state = 42)
nanodrug_response_df['Response_Cluster'] = km.fit_predict(X_scaled)

sil_score = silhouette_score(X_scaled, nanodrug_response_df['Response_Cluster'])
print(f'Silhouette Score: {sil_score:.3f}')

cluster_means = nanodrug_response_df.groupby('Response_Cluster').mean()

highest_apoptosis_cluster = cluster_means['Apoptosis_pct'].idxmax()
highest_apoptosis_value = cluster_means['Apoptosis_pct'].max()

print(f" Highest apoptosis cluster and its value : {highest_apoptosis_cluster}, {highest_apoptosis_value}")


lowest_mito_cluster = cluster_means['Mito_Potential_mV'].idxmin()
lowest_mito_value = cluster_means['Mito_Potential_mV'].min()

print(f" lowest Mito cluster and its value : {lowest_mito_cluster}, {lowest_mito_value}")

pca = PCA(n_components = 2, random_state = 42)
X_pca = pca.fit_transform(X_scaled)

plt.scatter(X_pca[:, 0], X_pca[:, 1], c = nanodrug_response_df['Response_Cluster'], cmap = 'viridis', s = 50, alpha = 0.6, edgecolors='black', marker = 's' )
plt.title('Principal Component Analysis Plot')
plt.xlabel('PC1')
plt.ylabel('PC2')
plt.grid(True, linestyle = '--')

plt.show()
