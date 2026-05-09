import pandas as pd
from sklearn.ensemble import RandomForestClassifier
import pickle

# Load data
df = pd.read_csv("data/loan_data.csv")

# Clean
df = df.dropna()
df["Loan_Status"] = df["Loan_Status"].map({"Y":1, "N":0})

# Features & target
X = df[["Income", "LoanAmount", "CreditScore"]]
y = df["Loan_Status"]

# Train model
model = RandomForestClassifier()
model.fit(X, y)

# Save model
with open("model/model.pkl", "wb") as f:
    pickle.dump(model, f)

print("✅ Model saved successfully")