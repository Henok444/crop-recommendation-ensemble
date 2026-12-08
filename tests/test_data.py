import pytest
from src.Crop_recommendation.data import data_dir

if not (data_dir / "Crop_recommendation.csv").exists():
    pytest.skip(
        "Crop_recommendation.csv not found; run scripts/download_data.py",
        allow_module_level=True,
    )

from src.Crop_recommendation.data import load_data 

def test_load_data():
    df = load_data()

    assert df.shape == (2200,8)
    assert len(df.columns) == 8