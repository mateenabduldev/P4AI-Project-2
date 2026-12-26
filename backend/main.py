from pathlib import Path
from typing import Literal, Optional
import joblib
import pandas as pd
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)

model_path = Path(__file__).resolve().parent / "stroke_pipeline.joblib"
model = joblib.load(model_path)


class Patient(BaseModel):
    gender: Literal["Male", "Female", "Other"]
    age: float = Field(ge=0, le=120)
    hypertension: Literal[0, 1]
    heart_disease: Literal[0, 1]
    ever_married: Literal["Yes", "No"]
    work_type: Literal["Private", "Self-employed", "Govt_job", "children", "Never_worked"]
    Residence_type: Literal["Urban", "Rural"]
    avg_glucose_level: float = Field(gt=0)
    bmi: Optional[float] = Field(default=None, gt=0)
    smoking_status: Literal["formerly smoked", "never smoked", "smokes", "Unknown"]


@app.get("/")
def root():
    return {"status": "ok"}


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/predict")
def predict(patient: Patient):
    row = patient.model_dump()
    bmi_imputed = row["bmi"] is None
    if bmi_imputed:
        row["bmi"] = float("nan")
    df = pd.DataFrame([row])
    pred = int(model.predict(df)[0])
    prob = float(model.predict_proba(df)[0, 1])
    return {
        "prediction": pred,
        "label": "High Risk" if pred == 1 else "Low Risk",
        "probability": round(prob, 4),
        "bmi_imputed": bmi_imputed,
    }