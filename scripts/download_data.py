"""Download the Crop Recommendation dataset into data/.

Source: Kaggle, "Crop Recommendation Dataset" by Atharva Ingle
https://www.kaggle.com/datasets/atharvaingle/crop-recommendation-dataset

The CSV is not committed to this repository. Run:

    pip install kagglehub          # or: uv run --with kagglehub ...
    python scripts/download_data.py

Public datasets download without Kaggle credentials; if Kaggle asks for
them, set KAGGLE_USERNAME / KAGGLE_KEY or place kaggle.json in ~/.kaggle/.
"""
from __future__ import annotations

import hashlib
import shutil
import sys
from pathlib import Path

DATASET = "atharvaingle/crop-recommendation-dataset"
FILENAME = "Crop_recommendation.csv"
# MD5 of the copy used to produce the results in this repository.
EXPECTED_MD5 = "5e743dd4cf49f84d23a904cd51c9b5b8"

DATA_DIR = Path(__file__).resolve().parents[1] / "data"


def md5(path: Path) -> str:
    return hashlib.md5(path.read_bytes()).hexdigest()


def main() -> int:
    target = DATA_DIR / FILENAME
    if target.exists():
        print(f"{target} already exists; nothing to do.")
        return 0

    try:
        import kagglehub
    except ImportError:
        print("kagglehub is not installed: pip install kagglehub", file=sys.stderr)
        return 1

    source_dir = Path(kagglehub.dataset_download(DATASET))
    source = source_dir / FILENAME
    if not source.exists():
        print(f"{FILENAME} not found in {source_dir}", file=sys.stderr)
        return 1

    DATA_DIR.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(source, target)

    digest = md5(target)
    if digest != EXPECTED_MD5:
        print(
            f"Warning: MD5 {digest} differs from the expected {EXPECTED_MD5}; "
            "results may not reproduce exactly.",
            file=sys.stderr,
        )
    print(f"Saved {target}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
