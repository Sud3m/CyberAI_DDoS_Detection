import pandas as pd
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestClassifier

#Load data
df = pd.read_csv('../data/cleaned_ddos_data.csv')
X = df.drop('Label', axis=1)
y = df['Label']

#Train the model
model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X, y)

#Get Feature Importances
importances = model.feature_importances_
feature_names = X.columns
feature_importance_df = pd.DataFrame({'Feature': feature_names, 'Importance': importances})
feature_importance_df = feature_importance_df.sort_values(by='Importance', ascending=False)

#Plot the Top 10 Features
plt.figure(figsize=(12, 6))
plt.barh(feature_importance_df['Feature'][:10], feature_importance_df['Importance'][:10], color='skyblue')
plt.xlabel('Importance Score')
plt.title('Top 10 Most Important Features to Detect DDoS')
plt.gca().invert_yaxis()
plt.tight_layout()
plt.show()