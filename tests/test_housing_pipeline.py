import pandas as pd
import project_housing_price as hp
import pytest


@pytest.fixture(scope="module")
def sample():
    return pd.read_csv(hp.INPUT_FILE)


def test_split_is_disjoint_and_stratified_by_income(sample):
    train, test = hp.split_by_income(sample)
    assert set(train.index).isdisjoint(test.index)
    assert len(test) / len(sample) == pytest.approx(0.2, abs=0.001)
    high_income = [(part["median_income"] > 6).mean() for part in (train, test)]
    assert high_income[0] == pytest.approx(high_income[1], abs=0.005)
    assert "income_cat" not in train.columns


def test_prediction_ignores_the_label_column(sample):
    train, test = hp.split_by_income(sample.head(600))
    model, pipeline = hp.train_model(train, n_estimators=5)
    with_label = hp.predict(model, pipeline, test)
    without_label = hp.predict(model, pipeline, test.drop(columns=hp.TARGET_COLUMN))
    assert with_label[hp.TARGET_COLUMN].equals(without_label[hp.TARGET_COLUMN])


def test_predict_rejects_missing_columns(sample):
    with pytest.raises(ValueError, match="households"):
        hp.predict(None, None, sample.drop(columns="households"))


def test_train_then_predict_then_evaluate(sample, tmp_path, monkeypatch, capsys):
    """The default command trains on the first run and predicts on the second."""
    for name in ("DATA_FILE", "INPUT_FILE", "OUTPUT_FILE", "MODEL_FILE", "PIPELINE_FILE"):
        monkeypatch.setattr(hp, name, tmp_path / getattr(hp, name).name)
    sample.head(600).to_csv(hp.DATA_FILE, index=False)

    hp.main([])
    assert hp.MODEL_FILE.exists() and not hp.OUTPUT_FILE.exists()
    hp.main([])
    assert len(pd.read_csv(hp.OUTPUT_FILE)) == len(pd.read_csv(hp.INPUT_FILE)) == 120
    hp.main(["evaluate"])
    assert "Random forest" in capsys.readouterr().out


def test_missing_dataset_gives_a_clear_error(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(hp, "DATA_FILE", tmp_path / "housing.csv")
    with pytest.raises(SystemExit):
        hp.main(["train"])
    assert "README.md" in capsys.readouterr().err


def test_committed_predictions_match_the_documented_metrics(sample):
    scores = hp.evaluate_predictions(sample, pd.read_csv(hp.OUTPUT_FILE))
    assert scores.loc["Random forest", "r2"] == pytest.approx(0.829, abs=0.001)
    assert scores.loc["Random forest", "rmse"] == pytest.approx(47_198, abs=1)


def test_evaluation_rejects_mismatched_rows(sample):
    with pytest.raises(ValueError, match="same rows"):
        hp.evaluate_predictions(sample, sample.iloc[::-1].reset_index(drop=True))
