from pathlib import Path
import kagglehub
import pandas as pd
from dotenv import load_dotenv
from kagglehub import KaggleDatasetAdapter

root = Path(__file__).resolve().parent.parent
load_dotenv(root / ".env")

csv_path = root / "data" / "stroke.csv"

if csv_path.exists():
    stroke = pd.read_csv(csv_path)
else:
    stroke = kagglehub.dataset_load(
        KaggleDatasetAdapter.PANDAS,
        "fedesoriano/stroke-prediction-dataset",
        "healthcare-dataset-stroke-data.csv",
    )
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    stroke.to_csv(csv_path, index=False)