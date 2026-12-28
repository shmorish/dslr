import subprocess

import pytest

from conftest import ROOT, TEST, TRAIN
from dslr.ja import JA, width

ENGLISH = [w for w in JA if not w.endswith("%")]


def assert_japanese_only(out):
    assert not [w for w in ENGLISH if w in out] and not out.isascii(), out


@pytest.mark.parametrize("args", [(TRAIN, "--ja"), ("--ja", TRAIN)])
def test_describe(run, args):
    out = run("scripts/describe.py", *args).stdout
    lines = out.splitlines()
    assert_japanese_only(out)
    assert lines[0].split()[:2] == ["通し番号", "数占い"] and lines[1].split()[:2] == ["件数", "1600.000000"]
    assert len({width(l) for l in lines}) == 1  # 全角文字があっても列がそろう


def test_train_predict_explain(run, tmp_path):
    assert_japanese_only(run("scripts/logreg_train.py", "--ja", TRAIN, "minibatch").stdout)
    assert_japanese_only(run("scripts/logreg_predict.py", TEST, "weights.json", "--ja").stdout)
    assert (tmp_path / "houses.csv").read_text().isascii()  # 提出形式は英語のまま
    out = run("scripts/explain_student.py", TRAIN, "weights.json", "184", "o.png", "--ja").stdout
    assert_japanese_only(out)
    assert "スリザリン" in out and "実際の寮: レイブンクロー" in out


@pytest.mark.parametrize("script", ["histogram", "scatter_plot", "pair_plot"])
def test_plots(run, tmp_path, script):
    r = run(f"scripts/{script}.py", TRAIN, "o.png", "--ja")
    assert r.returncode == 0 and "グラフを o.png に保存しました" in r.stdout, r.stderr
    assert (tmp_path / "o.png").exists()


def test_errors(run):
    assert "エラー: none.csv を読み込めません" in run("scripts/describe.py", "none.csv", "--ja").stderr
    assert "寮のラベルがありません" in run("scripts/histogram.py", TEST, "--ja").stderr


@pytest.mark.parametrize("goals, expected", [(["ja", "describe"], True), (["describe", "ja"], True), (["describe"], False)])
def test_make_ja(goals, expected):
    r = subprocess.run(["make", "-n", *goals], cwd=ROOT, capture_output=True, text=True)
    assert r.returncode == 0 and ("--ja" in r.stdout) == expected
