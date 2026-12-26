from pathlib import Path
import joblib
import pandas as pd

model_path = Path(__file__).resolve().parent.parent / "backend" / "stroke_pipeline.joblib"
model = joblib.load(model_path)

samples = pd.DataFrame([
    {
        "gender": "Female",
        "age": 24.0,
        "hypertension": 0,
        "heart_disease": 0,
        "ever_married": "No",
        "work_type": "Private",
        "Residence_type": "Urban",
        "avg_glucose_level": 88.5,
        "bmi": 22.1,
        "smoking_status": "never smoked",
    },
    {
        "gender": "Male",
        "age": 72.0,
        "hypertension": 1,
        "heart_disease": 1,
        "ever_married": "Yes",
        "work_type": "Private",
        "Residence_type": "Urban",
        "avg_glucose_level": 225.4,
        "bmi": float("nan"),
        "smoking_status": "formerly smoked",
    },
])

preds = model.predict(samples)
probs = model.predict_proba(samples)[:, 1]

for i in range(len(samples)):
    print("Row", i + 1, "-> prediction:", int(preds[i]), "prob:", round(float(probs[i]), 3))