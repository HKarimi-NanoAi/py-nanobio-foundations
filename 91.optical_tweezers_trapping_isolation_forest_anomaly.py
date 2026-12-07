#Topic: Optical Tweezers Submicron Particle Trapping Anomaly Detection
#Description: Standardizing biophysical optical trapping parameters (Trapping Force, Resonance Shift, Brownian RMS Displacement), applying Isolation Forest (contamination=0.16) to detect rare trapping anomalies (-1 vs. 1), computing anomaly decision scores, and visualizing detected events.
#Application: Nanophotonics, plasmonic/optical tweezers signal analysis, and single-particle anomaly detection.
#__________________________________________________________________________________________

import pandas as pd
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import IsolationForest

trapping_df = pd.DataFrame({
    'Trapping_Force_pN': [2.1, 2.3, 2.0, 2.2, 2.4, 2.1, 2.2, 2.3, 2.0, 2.1, 9.8, 11.2],
    'Resonance_Shift_nm': [0.4, 0.5, 0.4, 0.45, 0.5, 0.42, 0.48, 0.44, 0.41, 0.46, 4.9, 5.6],
    'Brownian_RMS_nm': [45, 48, 44, 46, 49, 45, 47, 46, 43, 45, 12, 10]
})

X = trapping_df[['Trapping_Force_pN','Resonance_Shift_nm','Brownian_RMS_nm']]
X_scaled = StandardScaler().fit_transform(X)

iso_for = IsolationForest(contamination = 0.16, random_state = 42)
trapping_df['Anomaly_Label'] = iso_for.fit_predict(X_scaled)
trapping_df['Anomaly_Score'] = iso_for.decision_function(X_scaled)

print(trapping_df)

plt.scatter(trapping_df['Trapping_Force_pN'], trapping_df['Resonance_Shift_nm'], c = trapping_df['Anomaly_Label'], cmap = 'coolwarm', s = 50, alpha = 0.6, edgecolors='black', marker = 'v' )
plt.title('Optical Tweezers Submicron Anomaly Detection IsolationForest')
plt.xlabel('Trapping Force(pN)')
plt.ylabel('Resonance Shift(nm)')
plt.grid(True, linestyle = ':')

plt.show()
