import pandas as pd

df = pd.read_csv('../data/ddos_data.csv')

df.columns = df.columns.str.strip()

print("--- Data Summary ---")
print(df['Label'].value_counts())
print("\n--- First 5 Line ---")
print(df.head())