import heart_disease as hd
import joblib
import numpy as np
import pytest


@pytest.fixture(scope="module")
def data():
    return hd.load_data()


@pytest.fixture(scope="module")
def model(data):
    X_train, _, y_train, _ = hd.split_data(data)
    return hd.build_model().fit(X_train, y_train)


def test_load_data_parses_missing_values_and_binary_target(data):
    assert data.shape == (303, 14)
    assert data["ca"].isna().sum() == 4
    assert data["thal"].isna().sum() == 2
    assert set(data["target"]) == {0, 1}


def test_split_is_disjoint_stratified_and_reproducible(data):
    X_train, X_test, y_train, y_test = hd.split_data(data)
    assert set(X_train.index).isdisjoint(X_test.index)
    assert y_train.mean() == pytest.approx(y_test.mean(), abs=0.02)
    assert X_test.index.equals(hd.split_data(data)[1].index)


def test_prediction_agrees_with_probability(model, data):
    result = hd.predict(model, data)
    assert result["disease_probability"].between(0, 1).all()
    assert (result["prediction"] == (result["disease_probability"] > 0.5)).all()


def test_predict_handles_missing_values_and_unseen_categories(model, data):
    patient = data.head(1).copy()
    patient["ca"] = np.nan
    patient["thal"] = 99
    assert len(hd.predict(model, patient)) == 1


def test_predict_rejects_missing_columns(model, data):
    with pytest.raises(ValueError, match="chol"):
        hd.predict(model, data.drop(columns="chol"))


def test_committed_model_loads_and_matches_a_fresh_fit(model, data):
    saved = joblib.load(hd.MODEL_FILE)
    expected = hd.predict(model, data)["disease_probability"]
    actual = hd.predict(saved, data)["disease_probability"]
    np.testing.assert_allclose(actual, expected, atol=1e-6)
