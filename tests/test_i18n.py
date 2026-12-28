import ast
import string
import subprocess

import pytest

from conftest import ROOT, TEST, TRAIN
from dslr.i18n import MESSAGES, width

EN, JA = MESSAGES["en"], MESSAGES["ja"]

# 科目名・寮名・統計量名など、画面にそのまま出る単語
ENGLISH = [w for w in EN if w.replace(" ", "").isalpha() and w[0].isupper()]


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


@pytest.mark.parametrize("script", sorted((ROOT / "scripts").glob("*.py")), ids=lambda p: p.stem)
def test_usage(run, script):
    en, ja = run(script).stderr, run(script, "--ja").stderr
    assert en.startswith(f"usage: {script.name} ") and ja.startswith(f"使い方: {script.name} ")


def test_errors(run):
    assert "エラー: none.csv を読み込めません" in run("scripts/describe.py", "none.csv", "--ja").stderr
    assert "寮のラベルがありません" in run("scripts/histogram.py", TEST, "--ja").stderr


@pytest.mark.parametrize("goals, expected", [(["ja", "describe"], True), (["describe", "ja"], True), (["describe"], False)])
def test_make_ja(goals, expected):
    r = subprocess.run(["make", "-n", *goals], cwd=ROOT, capture_output=True, text=True)
    assert r.returncode == 0 and ("--ja" in r.stdout) == expected


def fields(template):
    return {name for _, name, _, _ in string.Formatter().parse(template) if name}


def test_both_languages_have_the_same_keys_and_placeholders():
    assert set(MESSAGES) == {"en", "ja"} and set(EN) == set(JA)
    for key in EN:
        assert fields(EN[key]) == fields(JA[key]), key


def test_every_key_in_the_code_exists():
    used = set()
    for path in [*ROOT.glob("dslr/*.py"), *ROOT.glob("scripts/*.py")]:
        for node in ast.walk(ast.parse(path.read_text())):
            if isinstance(node, ast.Call) and node.args and isinstance(node.args[0], ast.Constant):
                if (getattr(node.func, "id", None) or getattr(node.func, "attr", None)) in ("tr", "text"):
                    if isinstance(node.args[0].value, str):
                        used.add(node.args[0].value)
    assert len(used) > 20 and used <= set(JA), used - set(JA)
