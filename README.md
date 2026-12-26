# Stroke Risk Classifier (Project 2)

End-to-end scikit-learn Pipeline trained on the Kaggle Stroke Prediction dataset (`fedesoriano/stroke-prediction-dataset`), tuned with 5-fold stratified `GridSearchCV` using F1 score, saved with `joblib`, served with FastAPI, and connected to a static web frontend.

## Run Locally
1. Create `.env` from `.env.example` and add `KAGGLE_API_TOKEN`.
2. `pip install -r requirements.txt`
3. `python ml/train.py`
4. `python ml/predict.py`
5. `cd backend && uvicorn main:app --reload`
6. Open `frontend/index.html` with Live Server in VS Code.