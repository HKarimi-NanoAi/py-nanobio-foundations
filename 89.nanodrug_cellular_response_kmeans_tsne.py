#Topic: Nanodrug Cellular Response Clustering & Non-Linear Projection via t-SNE
#Description: Standardizing 4-dimensional nanodrug cytotoxicity and uptake metrics (Drug Uptake, ROS Level, Mitochondrial Membrane Potential, Apoptosis), clustering cellular responses via K-Means (K=3), validating with Silhouette Score, and visualizing non-linear clusters via t-SNE.
#Application: Nanomedicine screening, high-content cellular phenotyping and non-linear manifold visualization in computational biology.
#______________________________________________________________

import pandas as pd
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.manifold import TSNE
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

tsne = TSNE(n_components = 2, perplexity = 3, random_state = 42)
X_tsne = tsne.fit_transform(X_scaled)
print("The shape of X_TSNE", X_tsne.shape)

plt.figure(figsize=(7, 5))
plt.scatter(X_tsne[:, 0], X_tsne[:, 1], c = nanodrug_response_df['Response_Cluster'], cmap='plasma', s=60, alpha=0.95, edgecolors='black')
plt.xlabel("t-SNE Dimension 1")
plt.ylabel("t-SNE Dimension 2")
plt.title("t-SNE Visualization")
plt.grid(True, alpha=0.3)
plt.show()
