# Stroke Risk Prediction — P4AI Project 2

![Python](https://img.shields.io/badge/Python-3.x-3776AB?logo=python&logoColor=white)
![FastAPI](https://img.shields.io/badge/Backend-FastAPI-009688?logo=fastapi&logoColor=white)
![scikit-learn](https://img.shields.io/badge/ML-scikit--learn-F7931E?logo=scikitlearn&logoColor=white)
![Kaggle](https://img.shields.io/badge/Dataset-Kaggle-20BEFF?logo=kaggle&logoColor=white)
![Vercel](https://img.shields.io/badge/Frontend-Vercel-000000?logo=vercel&logoColor=white)

A decoupled machine learning web application built for **Programming for Artificial Intelligence (Project 2)** at the **University of Engineering and Technology (UET), Lahore**. It pairs an offline `scikit-learn` training pipeline with a **FastAPI** inference backend and a static **Vercel** frontend to estimate stroke risk from ten clinical and demographic attributes.

**Live Frontend:** https://p4ai-project-2-frontend.vercel.app *(requires an active backend instance to serve predictions — see [Deployment Notes](#deployment-notes))*

---

## System Architecture

```mermaid
flowchart LR
    A["Kaggle Dataset<br/>kagglehub"] --> B["Local Cache<br/>data/stroke.csv"]
    B --> C["Offline Training<br/>ml/train.py"]
    C --> D["Serialized Pipeline<br/>backend/stroke_pipeline.joblib"]
    D --> E["FastAPI Backend<br/>backend/main.py<br/>127.0.0.1:8000"]
    F["Vercel Frontend<br/>Static Web UI"] -. "POST /predict" .-> E
    G["Postman / Swagger<br/>/docs & /health"] -. "API Checks" .-> E

    classDef data fill:#e0f2fe,stroke:#0284c7,stroke-width:1.5px,color:#0c4a6e
    classDef ml fill:#fef3c7,stroke:#d97706,stroke-width:1.5px,color:#78350f
    classDef api fill:#dcfce7,stroke:#16a34a,stroke-width:1.5px,color:#14532d
    classDef client fill:#ede9fe,stroke:#7c3aed,stroke-width:1.5px,color:#4c1d95
    class A,B data
    class C,D ml
    class E api
    class F,G client
```

---

## Dataset Profile

Data is fetched programmatically from Kaggle via `kagglehub` (`KaggleDatasetAdapter.PANDAS`) and cached locally at `data/stroke.csv`.

| Attribute | Value |
| :--- | :--- |
| **Canonical Handle** | `fedesoriano/stroke-prediction-dataset` |
| **Source File** | `healthcare-dataset-stroke-data.csv` |
| **Shape** | `5,110` rows × `12` columns (`10` modeling features after dropping `id` and `stroke`) |
| **Missing Values** | `201` missing entries in `bmi` (`0` across all remaining columns) |
| **Negative Class (`stroke = 0`)** | `4,861` rows (`95.13%`) |
| **Positive Class (`stroke = 1`)** | `249` rows (`4.87%`) |
| **Train / Test Split (`test_size=0.2`)** | `4,088` train rows `(4088, 10)` / `1,022` test rows `(1022, 10)` |

**Features Used:** `gender`, `age`, `hypertension`, `heart_disease`, `ever_married`, `work_type`, `Residence_type`, `avg_glucose_level`, `bmi`, `smoking_status`.

---

## Model Training & Evaluation

Offline preprocessing, model selection, and held-out evaluation live in `ml/train.py`. Missing `bmi` values are handled inside the `scikit-learn` pipeline via `SimpleImputer` before serializing the complete artifact to `backend/stroke_pipeline.joblib`, mitigating leakage between training and inference.

### Tuned Model Summary
* **Selected Parameters:** `{'model__C': 0.01, 'model__class_weight': 'balanced'}`
* **Search Scope:** `40` total cross-validation fits (`Best CV F1: 0.229`; comparison run logged `RF CV F1: 0.23`)
* **Generalization Gap (`CV − Test F1`):** `-0.0032`

### Baseline vs. Tuned Pipeline (1,022-Row Test Set)

| Metric | Majority-Class Dummy Baseline | Tuned Model | Interpretation |
| :--- | :---: | :---: | :--- |
| **Accuracy** | `0.9511` (`95.11%`) | `0.7407` (`74.07%`) | Raw accuracy favors always predicting `0` on skewed data |
| **F1 Score (`stroke = 1`)** | `0.0000` | `0.2319` | Captures positive cases where the dummy fails completely |
| **Recall (`stroke = 1`)** | `0.00` | `0.80` | Flags **40 of 50** actual positive test cases |
| **Precision (`stroke = 1`)** | `0.0000` | `0.1356` | Accepts more false positives to minimize missed risks |

> **Why `95.11%` Is Not the Model's Score:** Because `95.13%` of records are negative, a trivial classifier predicting "no stroke" for everyone achieves `95.11%` accuracy with `0.0` F1. Enabling `class_weight='balanced'` deliberately trades raw accuracy and precision for substantially stronger recall on the minority class.

### Held-Out Classification Report

| Class / Average | Precision | Recall | F1-Score | Support |
| :--- | :---: | :---: | :---: | :---: |
| **`0` (No Stroke)** | `0.99` | `0.74` | `0.84` | `972` |
| **`1` (Stroke)** | `0.14` | `0.80` | `0.23` | `50` |
| **Accuracy** | — | — | `0.74` | `1,022` |
| **Macro Avg** | `0.56` | `0.77` | `0.54` | `1,022` |
| **Weighted Avg** | `0.94` | `0.74` | `0.81` | `1,022` |

---

## Repository Structure

| Path | Role |
| :--- | :--- |
| `backend/` | FastAPI service (`main.py`) and exported pipeline artifact (`stroke_pipeline.joblib`) |
| `ml/` | Offline training, evaluation, and serialization script (`train.py`) |
| `frontend/` | Decoupled static web interface deployed to Vercel |
| `data/` | Locally cached dataset (`stroke.csv`) downloaded from Kaggle |
| `outputs/` | Project evaluation outputs and generated artifacts |
| `postman/` | Saved Postman API test collection / exports |
| `requirements.txt` | Python dependencies required for training and serving |
| `.gitignore` | Excludes `.env`, `.venv/`, `__pycache__/`, `*.pyc`, `.vscode/`, and `.postman/` |
| `.gitattributes` | Git line-ending and repository attribute configuration |

---

## Environment Configuration

Create a local `.env` file in the repository root (already excluded from Git by `.gitignore`):

```env
KAGGLE_DATASET=fedesoriano/stroke-prediction-dataset
KAGGLE_FILE=healthcare-dataset-stroke-data.csv
API_URL=[http://127.0.0.1:8000](http://127.0.0.1:8000)
```

| Variable | Purpose |
| :--- | :--- |
| `KAGGLE_DATASET` | Upstream Kaggle dataset handle (equivalent to the data-source endpoint) |
| `KAGGLE_FILE` | Target CSV filename inside the Kaggle dataset |
| `API_URL` | Local FastAPI server address during development and viva verification |

> **Caching Note:** If `data/stroke.csv` already exists, the training script reads the local cache directly and bypasses `kagglehub`. Delete `data/stroke.csv` whenever you want to verify a fresh remote fetch.

---

## Local Setup & Execution

### 1. Clone and Create a Virtual Environment

```powershell
git clone [https://github.com/mateenabduldev/P4AI-Project-2.git](https://github.com/mateenabduldev/P4AI-Project-2.git)
cd P4AI-Project-2
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

### 2. Re-train the Pipeline (Optional)

A pre-trained `backend/stroke_pipeline.joblib` is generated by `ml/train.py`. Re-run this step to reproduce metrics or regenerate the model artifact:

```powershell
python ml/train.py
```

### 3. Start the FastAPI Backend

```powershell
cd backend
uvicorn main:app --reload --host 127.0.0.1 --port 8000
```

Keep this terminal open while testing. Interactive API documentation becomes available at `http://127.0.0.1:8000/docs`.

---

## API Verification

| Method & Endpoint | Description |
| :--- | :--- |
| `GET /health` | Confirms the FastAPI service and serialized model are ready |
| `POST /predict` | Accepts a single patient JSON payload (supports `"bmi": null` to trigger in-pipeline imputation) |
| `GET /docs` | Auto-generated Swagger UI for interactive endpoint testing |

### Example Response (Missing BMI Case)

```json
{
  "prediction": 1,
  "label": "High Risk",
  "probability": 0.9194,
  "bmi_imputed": true
}
```

Use the interactive `/docs` page or the saved assets in `postman/` to test `/health` and `POST /predict` directly against `http://127.0.0.1:8000`.

---

## Deployment Notes

* The **Vercel frontend** (`https://p4ai-project-2-frontend.vercel.app`) serves static HTML/CSS/JS and remains accessible at all times, **but does not execute Python inference**.
* Live predictions require a reachable FastAPI backend hosting `backend/main.py` and `stroke_pipeline.joblib`.
* When running the backend solely on local HTTP (`http://127.0.0.1:8000`), browsers may block requests from the HTTPS Vercel origin as mixed content; test directly via `http://127.0.0.1:8000/docs` or Postman for local verification, or host the backend behind an HTTPS URL and update `API_URL` in the frontend configuration before redeploying.

---

## Disclaimer & Author

This project is an academic coursework submission for **Programming for Artificial Intelligence** and is **not** a clinical diagnostic tool.

**Abd Ul Mateen** ([@mateenabduldev](https://github.com/mateenabduldev))  
BS Artificial Intelligence — University of Engineering and Technology (UET), Lahore

**Tuba Mubashar** ([@tubamubashar87-rgb](https://github.com/tubamubashar87-rgb))  
BS Artificial Intelligence — University of Engineering and Technology (UET), Lahore

**Ukasha Abdullah** ([@ukashaAbdullah] (https://github.com/ukashaAbdullah)  
BS Artificial Intelligence — University of Engineering and Technology (UET), Lahore

**Syed Jazim Hussain** ([@JazimHusain](https://github.com/JazimHusain))  
BS Artificial Intelligence, University of Engineering and Technology (UET), Lahore
