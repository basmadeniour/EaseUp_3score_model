from fastapi import FastAPI
from pydantic import BaseModel
import joblib
import pandas as pd

app = FastAPI(title="Depression Screener API")

model_data = joblib.load("models/depression_v12_adaptive_ordinal_clinical_20260410_234832.joblib")

model = model_data["best_model"]
scaler = model_data["scaler"]
features = model_data["feature_names"]

# =========================
# شكل البيانات اللي جاية من الموقع
# =========================
class UserInput(BaseModel):
    Anxious_On_Edge: float = 0
    Unable_Stop_Worrying: float = 0
    Trouble_Relaxing: float = 0
    Easily_Annoyed: float = 0
    Worry_Too_Much: float = 0
    Restless_Cannot_Sit: float = 0
    Afraid_Something_Awful: float = 0
    Upset_Academic_Issues: float = 0
    Unable_Control_Academic: float = 0
    Cannot_Cope_Academic_Tasks: float = 0

# =========================
# endpoint test
# =========================
@app.get("/")
def home():
    return {"message": "API is running"}

# =========================
# prediction endpoint
# =========================
@app.post("/predict")
def predict(data: UserInput):

    df = pd.DataFrame([data.dict()])

    # نفس features بتاعة التدريب
    for col in features:
        if col not in df.columns:
            df[col] = 0

    df = df[features]

    X_scaled = scaler.transform(df)

    pred = model.predict(X_scaled)[0]
    proba = model.predict_proba(X_scaled)[0]

    return {
        "prediction": str(pred),
        "probabilities": proba.tolist()
    }