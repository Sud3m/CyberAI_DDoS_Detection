import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, accuracy_score

#Load the cleaned data
df = pd.read_csv('../data/cleaned_ddos_data.csv')

#Split Data: Features (X) and Target (y)
#X = all columns except 'Label'
#y = only the 'Label' column
X = df.drop('Label', axis=1)
y = df['Label']

#Train-Test Split
#We train the AI on 80% of the data and test it on 20% to see if it actually learned.
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

#Initialize and Train the Model
#n_estimators=100 means we use 100 decision trees.
print("Training the Random Forest model...")
model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X_train, y_train)

# 5. Evaluate the Model
print("\nEvaluation Results:")
y_pred = model.predict(X_test)
print(f"Accuracy Score: {accuracy_score(y_test, y_pred):.4f}")
print("\nDetailed Report:")
print(classification_report(y_test, y_pred))