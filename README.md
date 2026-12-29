# Machine Learning Projects

Four small classical machine learning projects in Python: classification, regression, an end-to-end training and inference pipeline, and a content-based recommender.

> **Status: educational.** These are learning projects. They are not production-ready applications, and the heart disease and insurance models must not be used for real medical or financial decisions.

## Projects

| Project | Task | Maturity | Measured result |
|---|---|---|---|
| [heart-disease-classifier](heart-disease-classifier/) | Binary classification | Learning notebook with a small command line | 81.7% cross-validated accuracy (majority baseline 54.1%) |
| [insurance-cost-regression](insurance-cost-regression/) | Regression | Learning notebook with a small command line | Test R² 0.883, MAE $2,022 |
| [housing-ml-pipeline](housing-ml-pipeline/) | Regression pipeline | Script; the raw dataset must be downloaded to retrain | R² 0.829, RMSE $47,198 on the committed held-out predictions |
| [movie-recommender](movie-recommender/) | Content-based recommendation | Experiment | Precision@10 of 0.031: better than random (0.009), far below a popularity baseline (0.332) |

Each project's README explains how its numbers were measured and what limits them.

## Learning objectives

- Build preprocessing that is fitted on training data only, using scikit-learn pipelines.
- Compare models with cross-validation and against simple baselines.
- Handle a skewed regression target.
- Save a model, reload it and validate new inputs.
- Turn text into TF-IDF vectors and rank items by cosine similarity.
- Evaluate a recommender offline and interpret a negative result.

## Results at a glance

| Heart disease: confusion matrix on 61 test patients | Insurance: actual and predicted charges on the test set |
|---|---|
| ![Heart disease confusion matrix](assets/heart_confusion_matrix.png) | ![Actual and predicted insurance charges](assets/insurance_actual_vs_predicted.png) |

## Technology

Python, pandas, NumPy, scikit-learn, Matplotlib, Jupyter, joblib, pytest and Ruff.

## Repository structure

```
.
├── heart-disease-classifier/    # notebook, heart_disease.py, dataset, saved model
├── housing-ml-pipeline/         # project_housing_price.py, held-out input and predictions
├── insurance-cost-regression/   # notebook, insurance_cost.py, dataset
├── movie-recommender/           # two notebooks, movie_recommender.py, dataset
├── assets/                      # charts exported from the notebooks
├── tests/                       # fast tests for all four projects
├── requirements.txt             # runtime dependencies
├── requirements-dev.txt         # notebooks, tests and linting
└── pyproject.toml               # pytest and Ruff settings
```

Each project keeps its data and code side by side, so it can be read on its own.

## Installation

Requires **Python 3.12 or newer** (tested with 3.13).

```bash
git clone https://github.com/mirzaasadijaz/machine-learning-projects.git
cd machine-learning-projects
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements-dev.txt
```

Use `requirements.txt` instead if you only need the command-line scripts.

## Usage

Open the notebooks with `jupyter notebook`, or use the command line:

```bash
python heart-disease-classifier/heart_disease.py evaluate
python insurance-cost-regression/insurance_cost.py train
python housing-ml-pipeline/project_housing_price.py evaluate
python movie-recommender/movie_recommender.py title "Toy Story (1995)"
```

Random seeds are fixed at 42.

## Tests

```bash
pytest
ruff check .
```

The tests cover data loading, splits, input validation, the prediction code and the committed results. They train only small models and finish in a few seconds.

## Data sources

| Project | Source | Included here |
|---|---|---|
| Heart disease | [UCI Heart Disease, Cleveland subset](https://doi.org/10.24432/C52P4X) (CC BY 4.0) | Yes |
| Insurance | [Medical Cost Personal Datasets](https://www.kaggle.com/datasets/mirichoi0218/insurance) | Yes |
| Housing | [California Housing Prices](https://www.kaggle.com/datasets/camnugent/california-housing-prices) | Held-out 20% only |
| Movies | [MovieLens ml-latest-small](https://grouplens.org/datasets/movielens/latest/) (non-commercial terms, see its README in `dataset.zip`) | Yes |

## Limitations

- The datasets are small, old or both, and none of the models was validated on external data.
- Hyperparameters are mostly library defaults.
- Saved `.pkl` files depend on the scikit-learn version in `requirements.txt`. Only load `.pkl` files you trust, because loading one can execute code.
- The repository has no license file yet.

## Author

**Asad Ijaz**, [@mirzaasadijaz](https://github.com/mirzaasadijaz)
