import pytest

from app import app
from sleepwell import experiment
from sleepwell.data import load_data
from sleepwell.protocol import course_split


def test_course_split():
    X, y, *_ = load_data()
    train, test, folds = course_split(X, y)
    assert (len(train), len(test), len(folds)) == (261, 113, 5)
    assert not set(train).intersection(test)
    assert sorted(i for _, v in folds for i in v) == list(range(261))
    for fit, valid in folds:
        assert not set(fit).intersection(valid)
        assert set(y.iloc[train].iloc[valid]) == set(y)


@pytest.mark.parametrize("name", experiment.NAMES)
def test_full_flow(name, tmp_path, monkeypatch):
    monkeypatch.setattr(experiment, "ARTIFACTS", tmp_path)
    client = app.test_client()
    X, _, _, _, audit = load_data()
    args = {"model": name, "dataset": "sleep"}
    assert "Train " in client.post("/", data=dict(args, action="load")).text
    response = client.post("/", data=dict(args, action="train"))
    assert response.status_code == 200 and "trained and saved" in response.text
    result = experiment.load_saved(name, audit["sha256"])["results"]
    assert sum(map(sum, result["scores"]["confusion_matrix"])) == 113
    assert len(result["scores"]["roc"]) == 3
    assert 0 <= result["scores"]["auc"] <= 1
    assert "ROC curves" in client.post("/", data=dict(args, action="load")).text
    profile = dict(X.iloc[0], **args, action="predict")
    assert "Predicted category:" in client.post("/", data=profile).text
    profile["Age"] = "invalid"
    assert "Enter a number" in client.post("/", data=profile).text
