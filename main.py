import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix

df = pd.read_csv("creditcard.csv")

print(df.head())

print("Shape of Dataset:", df.shape)

print("\nDataset Information:")
print(df.info())

print("\nMissing Values:")
print(df.isnull().sum())

print("\nTransaction Count:")
print(df['Class'].value_counts())

print("\nDataset Summary:")
print(df.describe())

df['Class'].value_counts().plot(kind='bar')

plt.title("Genuine vs Fraud Transactions")
plt.xlabel("Transaction Type")
plt.ylabel("Count")

plt.show()

fraud_percentage = (df['Class'].sum() / len(df)) * 100

print("\nFraud Percentage:")
print(f"{fraud_percentage:.4f}%")

transaction_count = df['Class'].value_counts()

plt.figure(figsize=(6,6))

plt.pie(
    transaction_count,
    labels=['Genuine', 'Fraud'],
    autopct='%1.2f%%',
    startangle=90
)
import seaborn as sns

plt.figure(figsize=(12,8))

sns.heatmap(
    df.corr(),
    cmap="coolwarm"
)

plt.title("Correlation Heatmap")

plt.show()

X = df.drop(columns='Class')

y = df['Class']

print("Features Shape:", X.shape)
print("Target Shape:", y.shape)

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

print("Training Data:", X_train.shape)
print("Testing Data:", X_test.shape)

model = LogisticRegression(max_iter=1000)

model.fit(X_train, y_train)

print("Model Trained Successfully!")

y_pred = model.predict(X_test)

accuracy = accuracy_score(y_test, y_pred)

print("Model Accuracy:", accuracy)

cm = confusion_matrix(y_test, y_pred)

print("\nConfusion Matrix:")
print(cm)
from sklearn.metrics import classification_report
print("\nClassification Report:")
print(classification_report(y_test, y_pred))

result = X_test.copy()

result['Actual_Class'] = y_test.values

result['Predicted_Class'] = y_pred

print(result.head())

result.to_csv("fraud_prediction_results.csv", index=False)

print("Prediction file saved successfully!")

plt.figure(figsize=(6,5))

sns.heatmap(
    cm,
    annot=True,
    fmt='d',
    cmap='Blues',
    xticklabels=['Genuine','Fraud'],
    yticklabels=['Genuine','Fraud']
)

plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.title("Confusion Matrix")

plt.show()