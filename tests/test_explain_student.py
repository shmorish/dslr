import csv

import pytest

from conftest import TEST, TRAIN


@pytest.fixture
def weights(run, tmp_path):
    assert run("scripts/logreg_train.py", TRAIN).returncode == 0
    return tmp_path / "weights.json"


def test_agrees_with_logreg_predict(run, tmp_path, weights):
    run("scripts/logreg_predict.py", TEST, weights)
    with open(tmp_path / "houses.csv", newline="") as f:
        predicted = dict(list(csv.reader(f))[1:])
    for index in ("0", "1", "399"):
        r = run("scripts/explain_student.py", TEST, weights, index, "out.png", "--ja")
        assert r.returncode == 0 and f"Student {index}: {predicted[index]} (" in r.stdout, r.stderr
        assert (tmp_path / "out.png").exists()


def test_shows_actual_house_when_known(run, weights):
    r = run("scripts/explain_student.py", TRAIN, weights, "0", "out.png")
    assert "actual: Ravenclaw" in r.stdout


def test_errors(run, weights):
    script = "scripts/explain_student.py"
    assert "usage" in run(script, TEST, weights).stderr
    assert "no student with Index 9999" in run(script, TEST, weights, "9999").stderr
    assert "cannot load weights" in run(script, TEST, "nope.json", "0").stderr
