from pathlib import Path
import joblib
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    classification_report,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import (
    GridSearchCV,
    StratifiedKFold,
    cross_val_score,
    train_test_split,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from load import stroke

root = Path(__file__).resolve().parent.parent
out_dir = root / "outputs"
model_path = root / "backend" / "stroke_pipeline.joblib"
out_dir.mkdir(parents=True, exist_ok=True)
model_path.parent.mkdir(parents=True, exist_ok=True)

print("Shape:", stroke.shape)
print(stroke.isna().sum())

X = stroke.drop(columns=["id", "stroke"])
y = stroke["stroke"]

print("Class counts:")
print(y.value_counts())
print("Class share:")
print(y.value_counts(normalize=True).round(4))

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=42
)

print("Train/Test shapes:", X_train.shape, X_test.shape)

num = ["age", "hypertension", "heart_disease", "avg_glucose_level", "bmi"]
cat = ["gender", "ever_married", "work_type", "Residence_type", "smoking_status"]

num_pipe = Pipeline([
    ("impute", SimpleImputer(strategy="median")),
    ("scale", StandardScaler()),
])

cat_pipe = Pipeline([
    ("impute", SimpleImputer(strategy="most_frequent")),
    ("encode", OneHotEncoder(handle_unknown="ignore")),
])

prep = ColumnTransformer([
    ("num", num_pipe, num),
    ("cat", cat_pipe, cat),
])

cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

rf = Pipeline([
    ("prep", prep),
    ("model", RandomForestClassifier(class_weight="balanced", max_depth=8, random_state=42)),
])
rf_scores = cross_val_score(rf, X_train, y_train, cv=cv, scoring="f1")
print("RF CV F1:", round(rf_scores.mean(), 3))

clf = Pipeline([
    ("prep", prep),
    ("model", LogisticRegression(max_iter=1000, random_state=42)),
])

param_grid = {
    "model__C": [0.01, 0.1, 1, 10],
    "model__class_weight": [None, "balanced"],
}

search = GridSearchCV(clf, param_grid, cv=cv, scoring="f1")
search.fit(X_train, y_train)

total_fits = len(search.cv_results_["params"]) * cv.get_n_splits()
print("Total fits:", total_fits)
print("Best params:", search.best_params_)
print("Best CV F1:", round(search.best_score_, 3))

best = search.best_estimator_

dummy = DummyClassifier(strategy="most_frequent")
dummy.fit(X_train, y_train)
dummy_pred = dummy.predict(X_test)
print("Dummy accuracy:", round(accuracy_score(y_test, dummy_pred), 4))
print("Dummy F1:", round(f1_score(y_test, dummy_pred, zero_division=0), 4))

pred = best.predict(X_test)
proba = best.predict_proba(X_test)[:, 1]

test_f1 = f1_score(y_test, pred, zero_division=0)
print("Test accuracy:", round(accuracy_score(y_test, pred), 4))
print("Test precision:", round(precision_score(y_test, pred, zero_division=0), 4))
print("Test recall:", round(recall_score(y_test, pred, zero_division=0), 4))
print("Test F1:", round(test_f1, 4))
print("CV - Test F1 gap:", round(search.best_score_ - test_f1, 4))
print(classification_report(y_test, pred, zero_division=0))

sample_check = pd.DataFrame({
    "actual": y_test.values[:10],
    "predicted": pred[:10],
    "prob": proba[:10].round(3),
})
print(sample_check)

ConfusionMatrixDisplay.from_estimator(
    best, X_test, y_test, display_labels=["no stroke", "stroke"]
)
plt.savefig(out_dir / "confusion_matrix.png", bbox_inches="tight")
plt.close()

joblib.dump(best, model_path)
print("Saved model:", model_path)