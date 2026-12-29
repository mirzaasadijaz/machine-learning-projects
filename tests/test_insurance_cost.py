import insurance_cost as ic
import numpy as np
import pytest
from sklearn.linear_model import LinearRegression


@pytest.fixture(scope="module")
def split():
    return ic.split_data(ic.load_data())


@pytest.fixture(scope="module")
def model(split):
    train, _ = split
    return ic.build_model(LinearRegression()).fit(train[ic.FEATURE_COLUMNS], train["charges"])


def test_split_has_no_shared_rows(split):
    train, test = split
    assert (len(train), len(test)) == (1070, 268)
    assert train.merge(test, how="inner").empty


def test_log_target_model_predicts_dollars(model, split):
    _, test = split
    predicted = ic.predict(model, test)
    assert np.median(predicted) == pytest.approx(test["charges"].median(), rel=0.25)


def test_smoking_raises_the_prediction(model, split):
    person = split[1].head(1)
    smoker, non_smoker = person.assign(smoker="yes"), person.assign(smoker="no")
    assert ic.predict(model, smoker)[0] > ic.predict(model, non_smoker)[0]


def test_unknown_binary_value_is_rejected(model, split):
    with pytest.raises(ValueError, match="maybe"):
        ic.predict(model, split[1].head(1).assign(smoker="maybe"))


def test_predict_rejects_missing_columns(model, split):
    with pytest.raises(ValueError, match="bmi"):
        ic.predict(model, split[1].drop(columns="bmi"))


def test_regression_metrics_on_known_values():
    metrics = ic.regression_metrics([100.0, 200.0], [110.0, 180.0])
    assert metrics["mae"] == pytest.approx(15.0)
    assert metrics["rmse"] == pytest.approx(np.sqrt(250.0))
    assert metrics["mape"] == pytest.approx(0.10)
