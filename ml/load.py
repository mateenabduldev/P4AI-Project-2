import os
from pathlib import Path
import kagglehub
import pandas as pd
from dotenv import load_dotenv
from kagglehub import KaggleDatasetAdapter

root = Path(__file__).resolve().parent.parent
load_dotenv(dotenv_path=root / ".env", override=True)

dataset_handle = os.environ["KAGGLE_DATASET"]
dataset_file = os.environ["KAGGLE_FILE"]
csv_path = root / "data" / "stroke.csv"

if csv_path.exists():
    stroke = pd.read_csv(csv_path)
else:
    stroke = kagglehub.dataset_load(
        KaggleDatasetAdapter.PANDAS,
        dataset_handle,
        dataset_file,
    )
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    stroke.to_csv(csv_path, index=False)