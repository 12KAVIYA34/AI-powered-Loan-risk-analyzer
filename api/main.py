from fastapi import FastAPI
import pickle
import numpy as np
import shap
import ollama
from pydantic import BaseModel

class LoanRequest(BaseModel):
    income: float
    loan: float
    credit: float
    age: float
    employment: float
    existing_loans: float
app = FastAPI()

# ✅ 1. LOAD MODEL FIRST
model = pickle.load(open("model/model.pkl", "rb"))

# ✅ 2. THEN CREATE EXPLAINER
explainer = shap.TreeExplainer(model)


@app.get("/")
def home():
    return {"message": "Loan AI API is running 🚀"}


@app.post("/predict")
def predict(data: LoanRequest):
    try:
        # Model trained on 3 features only: income, loan, credit
        values = np.array([[
            data.income,
            data.loan,
            data.credit
        ]])

        pred = model.predict(values)[0]
        prob = model.predict_proba(values)[0][1]

        return {
            "prediction": int(pred),
            "confidence": float(prob),
            "ai_explanation": generate_ai_response({
                "income": data.income,
                "loan": data.loan,
                "credit": data.credit,
                "age": data.age,
                "employment": data.employment,
                "existing_loans": data.existing_loans
            }, int(pred), float(prob))
        }

    except Exception as e:
        import traceback
        return {"error": str(e), "details": traceback.format_exc()}


@app.post("/explain")
def explain(data: LoanRequest):
    try:
        # Model trained on 3 features only: income, loan, credit
        values = np.array([[
            data.income,
            data.loan,
            data.credit
        ]])
        
        feature_names = ["Income", "Loan Amount", "Credit Score"]
        
        # Use feature importance from the Random Forest model
        importances = model.feature_importances_
        
        # Create explanation dict
        explanation = {}
        for i, feature in enumerate(feature_names):
            explanation[feature] = float(importances[i])
        
        return {
            "shap_values": explanation
        }

    except Exception as e:
        import traceback
        return {"error": str(e), "details": traceback.format_exc()}

def generate_ai_response(data, prediction, confidence):

    prompt = f"""
    You are a financial risk advisor.

    User details:
    Income: {data['income']}
    Loan: {data['loan']}
    Credit Score: {data['credit']}
    Age: {data['age']}
    Employment Years: {data['employment']}
    Existing Loans: {data['existing_loans']}

    Prediction: {'Approved' if prediction==1 else 'Rejected'}
    Confidence: {confidence}

    Explain:
    1. Why this decision happened
    2. Risk level
    3. How to improve approval chances
    """

    response = ollama.chat(
        model="llama3",
        messages=[{"role": "user", "content": prompt}]
    )

    return response["message"]["content"]