# Medical Insurance Cost Regression

Predicts yearly medical charges from age, sex, BMI, number of children, smoking status and region.

> **Educational project.** The predictions are not insurance quotes.

## Files

| File | Purpose |
|---|---|
| `insurance.ipynb` | Exploration, model comparison, evaluation and conclusions |
| `insurance_cost.py` | Reusable preprocessing, model and command-line code |
| `insurance.csv` | Dataset: 1,338 rows, no missing values, one duplicated row |
| `charge_model.pkl` | Trained model. Not in the repository (about 42 MB); create it with the `train` command |

## Method

1. 80/20 train/test split, stratified by region, with seed 42.
2. Preprocessing inside the pipeline: one-hot encoding of `children` and `region`, 0/1 encoding of `sex` and `smoker`, scaling of `age` and `bmi`.
3. 5-fold cross-validation of five regressors and a mean baseline, each with a raw and a log-transformed target. All scores are computed in dollars.
4. The best configuration is refitted on the training set and evaluated on the test set.

## Results

**Cross-validation on the training set (R² mean ± standard deviation, better target variant of each model):**

| Model | Target | R² | MAE |
|---|---|---|---|
| **Random forest** | log | **0.842 ± 0.042** | **$2,281** |
| HistGradientBoosting | log | 0.831 ± 0.042 | $2,573 |
| Linear regression | raw | 0.732 ± 0.047 | $4,253 |
| Decision tree | log | 0.728 ± 0.047 | $2,933 |
| SVR (RBF) | raw | 0.502 ± 0.062 | $3,771 |
| Mean baseline | raw | -0.004 ± 0.006 | $9,021 |

**Random forest on the test set (268 people):**

| R² | MAE | RMSE | MAPE |
|---|---|---|---|
| 0.883 | $2,022 | $4,231 | 18.2% |

![Charges by BMI and smoking status](../assets/insurance_smoking_bmi.png)

Charges rise sharply with BMI for smokers but not for non-smokers, which is why tree-based models beat the linear model.

## Usage

Install the dependencies from the [repository root](../README.md#installation), then run from this folder:

```bash
python insurance_cost.py evaluate            # compare all models
python insurance_cost.py train               # train, test and save charge_model.pkl
python insurance_cost.py predict people.csv  # needs the 6 feature columns
```

From Python, after training:

```python
import joblib
import pandas as pd
from insurance_cost import MODEL_FILE, predict

person = pd.DataFrame([{
    "age": 19, "sex": "female", "bmi": 27.9, "children": 0, "smoker": "yes", "region": "southwest",
}])
print(predict(joblib.load(MODEL_FILE), person))  # dollars
```

The model takes the original text values and returns dollars. Models saved by earlier versions of the notebook expected 0/1 values and returned log charges, so retrain instead of reusing them.

## Limitations

- Some people's charges are strongly underestimated, because the six features do not explain those costs.
- One fixed test split, with untuned hyperparameters.
- `sex` and `region` are used as features. A real pricing system would need a legal and fairness review.

## Data source

[Medical Cost Personal Datasets](https://www.kaggle.com/datasets/mirichoi0218/insurance) on Kaggle.
