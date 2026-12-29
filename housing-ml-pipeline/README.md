# Housing ML Pipeline

One script that trains a random forest on California housing data, predicts on held-out rows and evaluates the predictions.

> **Educational project.** It demonstrates a training and inference workflow on 1990 census data. It does not estimate current house prices.

## Files

| File | Purpose |
|---|---|
| `project_housing_price.py` | Training, inference and evaluation |
| `input.csv` | The held-out 20% (4,128 rows) with the true values |
| `output.csv` | The same rows with `median_house_value` replaced by predictions |
| `pipeline.pkl` | Saved preprocessing from an earlier run |
| `model.pkl` | Trained model. Not in the repository; created by the `train` command |

## Method

1. Stratified 80/20 split by median-income band, with seed 42.
2. Median imputation and scaling of the numeric columns, one-hot encoding of `ocean_proximity`. Fitted on the training rows only.
3. `RandomForestRegressor` with default settings.

## Results

Measured by comparing the committed `output.csv` with the true values in `input.csv`:

| | RMSE | MAE | R² |
|---|---|---|---|
| Mean baseline | $114,163 | $90,678 | 0.000 |
| Random forest | $47,198 | $30,929 | 0.829 |

Reproduce this table without the raw dataset:

```bash
python project_housing_price.py evaluate
```

## Training from scratch

1. Install the dependencies from the [repository root](../README.md#installation).
2. Download [California Housing Prices](https://www.kaggle.com/datasets/camnugent/california-housing-prices) (20,640 rows) and save it as `dataset/archive/housing.csv` in this folder.
3. Run:

```bash
python project_housing_price.py train    # writes model.pkl, pipeline.pkl and input.csv
python project_housing_price.py predict  # writes output.csv
```

Without a command, the script trains if `model.pkl` is missing and predicts otherwise.

## Limitations

- The raw dataset is not in the repository, so the committed predictions were evaluated but the training run behind them was not repeated.
- 179 of the 4,128 held-out rows have the maximum value of $500,001, because the source data is capped. Predictions for expensive areas are unreliable.
- Only one model is trained, without cross-validation or tuning.
- Neighbouring areas appear in both sets, so the score may be optimistic for regions the model has never seen.
