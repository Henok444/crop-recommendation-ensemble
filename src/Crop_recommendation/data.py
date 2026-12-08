import pandas as pd 
from pathlib import Path
import os 
from dotenv import load_dotenv

load_dotenv()

# Defaults to <project root>/data when data_dir is not set (e.g. no .env file).
data_dir = Path(os.getenv("data_dir") or Path(__file__).resolve().parents[2] / "data")


def load_data():
    file_path = data_dir / "Crop_recommendation.csv"
    df = pd.DataFrame(pd.read_csv(file_path))
    return df 
