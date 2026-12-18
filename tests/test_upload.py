from io import BytesIO
from hashlib import sha256

import pytest

from app import app
from sleepwell import experiment
from sleepwell.data import load_data


def example():
    raw = load_data()[3]
    return raw.groupby("Sleep Disorder").head(20).to_csv(index=False).encode()


def upload(client, body, name="sample.csv"):
    return client.post("/", data={"action": "upload", "csv": (BytesIO(body), name)})


@pytest.mark.parametrize("name", experiment.NAMES)
def test_csv_workflow(name, tmp_path, monkeypatch):
    monkeypatch.setattr(experiment, "ARTIFACTS", tmp_path)
    client = app.test_client()
    body = example()
    result = upload(client, body)
    assert result.status_code == 200 and "60 records" in result.text
    args = dict(model=name, source=sha256(body).hexdigest())
    result = client.post("/", data=dict(args, action="train"))
    assert "42 training / 18 test" in result.text and "trained and saved" in result.text
    assert not list(tmp_path.iterdir())
    assert "ROC curves" in client.post("/", data=dict(args, action="load")).text
    values = dict(load_data()[0].iloc[0], **args, action="predict")
    assert "Predicted category:" in client.post("/", data=values).text
    assert "374 records" in app.test_client().get("/").text
    assert upload(client, b"wrong").status_code == 400
    assert "60 records" in client.get("/").text
    assert "374 records" in client.post("/", data={"action": "reset"}).text
    assert client.post("/", data=values).status_code == 409


def test_bad_files():
    client = app.test_client()
    assert client.get("/example.csv").status_code == 200
    assert upload(client, example(), "example.exe").status_code == 400
    assert upload(client, b"\xff").status_code == 400
    assert upload(client, b"x" * 1_200_000).status_code == 413
    assert upload(client, example().replace(b"126/83", b"bad")).status_code == 400
    assert upload(client, example().replace(b"Sleep Apnea", b"Other")).status_code == 400
    assert upload(client, load_data()[3].groupby("Sleep Disorder").head(5)
                  .to_csv(index=False).encode()).status_code == 400
