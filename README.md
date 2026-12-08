# Ensemble Learning for Precision Agriculture

Predict the most suitable crop for a field from seven soil and weather
measurements, compare two tree ensembles (Random Forest and XGBoost), and serve
the better one through a FastAPI REST API in Docker.

- **Live API:** https://crop-recommendation-ensemble-1.onrender.com
  (interactive docs at [`/docs`](https://crop-recommendation-ensemble-1.onrender.com/docs);
  free Render instance, so the first request after idling can take a while)
- **Lightweight API repo:** [crop-recommendation-api](https://github.com/Henok444/crop-recommendation-api)
  is a smaller, CI-tested FastAPI service for the same task.

## Problem

Given nitrogen (N), phosphorus (P), potassium (K), temperature, humidity, soil
pH and rainfall, recommend one of 22 crops. This is a multi-class
classification problem. The goal of the project is to compare bagging
(Random Forest) with boosting (XGBoost) under the same split and metric, and
to package the result as reusable, tested code and a deployable API.

## Dataset

[Crop Recommendation Dataset](https://www.kaggle.com/datasets/atharvaingle/crop-recommendation-dataset)
by Atharva Ingle (Kaggle): 2,200 rows, 7 numeric features, 1 target (`label`),
22 classes with 100 rows each, no missing values.

The CSV is **not committed** to this repository. Download it into `data/`:

```bash
pip install kagglehub
python scripts/download_data.py
```

or download `Crop_recommendation.csv` from the Kaggle page by hand and place it
at `data/Crop_recommendation.csv`. The script checks the file against the MD5
of the copy used for the results below.

## Results

Split: 80/20 stratified train/test, `random_state=42` (440 test rows).
Metric: weighted F1 on the test set.

**Modular pipeline** (`src/`, numbers from
[`results/reports/model_comparision.csv`](results/reports/model_comparision.csv);
hyperparameters from [`config/config.yaml`](config/config.yaml)):

| Model         | Hyperparameters                                                  | Test accuracy | Test weighted F1 |
|---------------|------------------------------------------------------------------|---------------|------------------|
| Random Forest | GridSearchCV (5-fold) best: `n_estimators=300, max_depth=10`     | 0.9932        | **0.9932**       |
| XGBoost       | `learning_rate=0.1, gamma=0`, up to 500 trees, early stopping 20 | 0.9864        | 0.9862           |

**Notebook** ([`notebooks/Practical_Ensemble_Learning_Precision_Agriculture.ipynb`](notebooks/Practical_Ensemble_Learning_Precision_Agriculture.ipynb),
printed cell outputs):

| Model         | Test weighted F1 | Notes                                                                              |
|---------------|------------------|------------------------------------------------------------------------------------|
| Random Forest | 0.9932           | GridSearchCV over `n_estimators` and `max_depth`                                   |
| XGBoost       | 0.9885           | GridSearchCV best `gamma=0, learning_rate=0.1` (CV F1 0.9836); early stopping kept 159 trees |

Random Forest is the better model in both runs and is the one the API serves.
The two XGBoost numbers differ because the notebook and the pipeline are
separate training runs. The dataset is small, balanced and well separated, so
near-perfect scores are expected; they say little about performance on real
field data from a different region.

## Architecture

```
client ──POST /predict (JSON)──▶ FastAPI (app/api.py)
                                   │ validate_features()  src/Crop_recommendation/validation.py
                                   │ predict()            src/Crop_recommendation/prediction.py
                                   │   ├─ models/random_forest.pkl  (loaded once at startup)
                                   │   └─ models/encoded_label.pkl  (class id → crop name)
                                   ▼
                         {"recommended_crop": "rice"}
```

Training and experiments live in `src/Crop_recommendation/` (data loading,
preprocessing, training, tuning, evaluation, experiment logging and
reporting), driven by `config/config.yaml`.

### Model artifacts are committed on purpose

`models/random_forest.pkl` and `models/encoded_label.pkl` are tracked in git
because the Docker image (and so the Render deployment) copies `models/` and
loads them at startup; the image does **not** train and does not need the
dataset. `models/xg_boost.pkl` is kept for comparison. The pickles were saved
with scikit-learn 1.7.2, which is pinned in `requirements.txt` so they load
correctly.

## How to run

### Local

```bash
git clone https://github.com/Henok444/crop-recommendation-ensemble.git
cd crop-recommendation-ensemble

python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

uvicorn app.api:app --reload        # http://127.0.0.1:8000/docs
```

A conda environment is also provided: `conda env create -f environment.yml`.

The dataset location defaults to `data/`. To use another folder, copy
`.env.example` to `.env` and change `data_dir`.

### Docker

```bash
docker build -t crop-recommendation-ensemble .
docker run --rm -p 8000:8000 crop-recommendation-ensemble
```

The container listens on `$PORT` (default 8000), which is what Render sets.

### Reproduce the experiments (needs the dataset)

```bash
python scripts/download_data.py
python -m src.Crop_recommendation.run_experiment
```

This tunes the Random Forest, trains XGBoost, writes one JSON log per run to
`results/` (git-ignored) and rebuilds `results/reports/model_comparision.csv`.
It does not overwrite the deployed model files.

### Tests

```bash
pip install pytest
python -m pytest -q
```

Tests that need the dataset (`test_data`, `test_model`, `test_preprocessing`,
`test_tuning`) are skipped with a message when `data/Crop_recommendation.csv`
is missing; validation and prediction tests run without it.

## API example

```bash
curl -X POST "https://crop-recommendation-ensemble-1.onrender.com/predict" \
  -H "Content-Type: application/json" \
  -d '{"N": 90, "P": 42, "K": 43, "temperature": 20.5, "humidity": 82.0, "ph": 6.5, "rainfall": 202.9}'
```

```json
{"recommended_crop": "rice"}
```

Other endpoints: `GET /` (service info), `GET /health`. Missing or non-numeric
features return HTTP 400.

## Project structure

```
app/api.py                   FastAPI app: /, /health, /predict
config/config.yaml           Split, hyperparameters, tuning grid, artifact paths
data/                        Dataset location (git-ignored; see "Dataset")
models/                      Trained model + label encoder used by the API
notebooks/                   EDA, tuning, evaluation, feature importance
results/reports/             Model comparison report (CSV)
scripts/download_data.py     Fetches the dataset from Kaggle
src/Crop_recommendation/     Data, preprocessing, training, tuning, evaluation,
                             experiment logging, prediction, validation
tests/                       pytest suite
Dockerfile                   Container image for the API (used by Render)
requirements.txt             pip dependencies
environment.yml              conda environment
```

## License

[MIT](LICENSE)
