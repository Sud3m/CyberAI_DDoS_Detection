import pandas as pd
import numpy as np

#Load the dataset
df = pd.read_csv('../data/ddos_data.csv')

# Clean column names (remove leading/trailing spaces)
df.columns = df.columns.str.strip()

#Handle missing and infinite values
#ML models cannot process 'Infinity' or 'NaN' values.
print("Cleaning infinite and null values...")
df.replace([np.inf, -np.inf], np.nan, inplace=True)
df.dropna(inplace=True)

#Label Encoding
#Mapping: BENIGN -> 0 (Normal), DDoS -> 1 (Attack)
#We convert text labels to numbers because models only understand math.
df['Label'] = df['Label'].map({'BENIGN': 0, 'DDoS': 1})

#Feature Selection (Simplified)
#For now, let's keep all numeric features to see how the model performs.
#We drop non-numeric columns if they exist (except our Label).
numeric_df = df.select_dtypes(include=[np.number])

print(f"Preprocessing complete. New shape: {numeric_df.shape}")
print("Label Distribution:\n", numeric_df['Label'].value_counts())

#Save the cleaned data for the training step
numeric_df.to_csv('../data/cleaned_ddos_data.csv', index=False)
print("Cleaned data saved as 'data/cleaned_ddos_data.csv'")