# Heart Disease Classification

Predicts whether a patient has heart disease from 13 clinical features, and compares a support vector machine (SVM) with simple baselines.

> **Educational project.** Not a medical device. Do not use it for diagnosis.

## Files

| File | Purpose |
|---|---|
| `heart_disease_main.ipynb` | Exploration, model comparison, evaluation and conclusions |
| `heart_disease.py` | Reusable loading, preprocessing, model and command-line code |
| `processed.cleveland.data` | Dataset, exactly as published by UCI |
| `heart_model.pkl` | Trained pipeline, saved with scikit-learn 1.10.0 |

## Dataset

The Cleveland subset of the UCI Heart Disease dataset: 303 patients, 164 without and 139 with disease. `ca` has 4 missing values and `thal` has 2.

| Column | Description |
|---|---|
| `age` | Age in years |
| `sex` | 1 = male, 0 = female |
| `cp` | Chest pain type (1 = typical angina, 2 = atypical angina, 3 = non-anginal pain, 4 = asymptomatic) |
| `trestbps` | Resting blood pressure (mm Hg) |
| `chol` | Serum cholesterol (mg/dl) |
| `fbs` | Fasting blood sugar > 120 mg/dl (1 = true, 0 = false) |
| `restecg` | Resting ECG (0 = normal, 1 = ST-T wave abnormality, 2 = left ventricular hypertrophy) |
| `thalach` | Maximum heart rate achieved |
| `exang` | Exercise-induced angina (1 = yes, 0 = no) |
| `oldpeak` | ST depression induced by exercise relative to rest |
| `slope` | Slope of the peak exercise ST segment (1 = up, 2 = flat, 3 = down) |
| `ca` | Number of major vessels (0 to 3) colored by fluoroscopy |
| `thal` | 3 = normal, 6 = fixed defect, 7 = reversible defect |
| `target` | Diagnosis from 0 to 4, converted to 0 = no disease, 1 = disease |

## Method

1. Stratified 80/20 train/test split with seed 42.
2. Preprocessing inside the pipeline, fitted on training rows only: imputation, one-hot encoding of the category codes and scaling of the numeric columns.
3. Repeated stratified 5-fold cross-validation (50 fits) on the training set.
4. One final evaluation of the SVM on the test set.

## Results

**Cross-validation on the training set (242 patients, mean ± standard deviation):**

| Model | Accuracy | Recall (disease) | ROC AUC |
|---|---|---|---|
| Majority class | 0.541 ± 0.006 | 0.000 ± 0.000 | 0.500 ± 0.000 |
| Logistic regression | 0.824 ± 0.047 | 0.765 ± 0.074 | 0.894 ± 0.037 |
| SVM (RBF) | 0.817 ± 0.050 | 0.773 ± 0.074 | 0.882 ± 0.040 |

**SVM on the test set (61 patients):** 90.2% accuracy, with 4 false positives and 2 false negatives.

Trust the cross-validated accuracy of about 82% over the test figure: with 61 patients, one patient changes the score by 1.6 points. Logistic regression does as well as the SVM, so the more complex model brings no measurable benefit here.

An earlier version reported 91.8% on the same split. The difference is one patient, caused by replacing the deprecated `SVC(probability=True)` with `CalibratedClassifierCV`. The new version also guarantees that the predicted class and the probability agree.

## Usage

Install the dependencies from the [repository root](../README.md#installation), then run from this folder:

```bash
python heart_disease.py evaluate              # cross-validate all models
python heart_disease.py train                 # train and save heart_model.pkl
python heart_disease.py predict patients.csv  # needs the 13 feature columns
```

From Python:

```python
import joblib
import pandas as pd
from heart_disease import MODEL_FILE, predict

patient = pd.DataFrame([{
    "age": 58, "sex": 1, "cp": 3, "trestbps": 132, "chol": 224, "fbs": 0, "restecg": 0,
    "thalach": 173, "exang": 0, "oldpeak": 3.2, "slope": 1, "ca": 2, "thal": 7,
}])
print(predict(joblib.load(MODEL_FILE), patient))
```

## Limitations

- 303 patients from one hospital, collected in the 1980s.
- The model misses roughly one in four patients with disease in cross-validation, at the default threshold.
- No hyperparameter tuning, external validation or fairness analysis.

## Citation

Janosi, A., Steinbrunn, W., Pfisterer, M., & Detrano, R. (1989). *Heart Disease* [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C52P4X. Licensed under CC BY 4.0.
