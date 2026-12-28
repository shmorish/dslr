import json
import sys

import numpy as np

from dslr.io import HOUSES
from dslr.ja import tr
from dslr.stats import mean, std

# pair_plot から選んだ特徴量。寮による差がない Arithmancy / Care of Magical Creatures と、
# Astronomy と同じ情報を持つ Defense Against the Dark Arts を除いている。
FEATURES = [
    "Astronomy",
    "Herbology",
    "Divination",
    "Muggle Studies",
    "Ancient Runes",
    "History of Magic",
    "Transfiguration",
    "Potions",
    "Charms",
    "Flying",
]


def sigmoid(z):
    return 1 / (1 + np.exp(-z))


def prepare(cols, features, means, stds):
    """欠損を学習データの平均で埋めて標準化し、先頭にバイアス列を付けた行列を返す。"""
    X = np.array([[means[f] if v is None else v for v in cols[f]] for f in features]).T
    X = (X - [means[f] for f in features]) / [stds[f] for f in features]
    return np.hstack([np.ones((len(X), 1)), X])


# 名前: (学習率, エポック数, バッチサイズ。None は全データ)
ALGOS = {"batch": (0.5, 1000, None), "minibatch": (0.1, 100, 32), "sgd": (0.01, 20, 1)}


def log_loss(X, y, theta):
    """J(θ) = −(1/m) Σ [y log h + (1−y) log(1−h)], log(0) にならないよう h の範囲を制限する。"""
    h = np.clip(sigmoid(X @ theta), 1e-15, 1 - 1e-15)
    return float(-(y * np.log(h) + (1 - y) * np.log(1 - h)).sum() / len(y))


def gradient_descent(X, y, algo="batch"):
    """勾配 dJ/dθ = Xᵀ(g(Xθ) − y) / m を使い、全データまたはシャッフルしたバッチごとに J(θ) を小さくする。

    (θ, [(エポック, J)]) を返す。J は開始時と、学習の 1/5 が進むごとに記録する。
    """
    lr, epochs, size = ALGOS[algo]
    rng = np.random.default_rng(0)
    theta = np.zeros(X.shape[1])
    history = [(0, log_loss(X, y, theta))]
    for epoch in range(1, epochs + 1):
        order = rng.permutation(len(y)) if size else np.arange(len(y))
        for start in range(0, len(y), size or len(y)):
            b = order[start:start + (size or len(y))]
            theta -= lr * X[b].T @ (sigmoid(X[b] @ theta) - y[b]) / len(b)
        if epoch % (epochs // 5) == 0:
            history.append((epoch, log_loss(X, y, theta)))
    return theta, history


def train(cols, houses, algo="batch"):
    for f in FEATURES:
        if f not in cols:
            sys.exit(tr(f"error: missing feature column '{f}'", f"エラー: 科目の列 '{f}' がありません"))
    means = {f: mean([v for v in cols[f] if v is not None]) for f in FEATURES}
    # 全員同じ値の列は標準偏差が 0 になる。1 で割ることにして 0 除算を避ける
    stds = {f: std([v for v in cols[f] if v is not None]) or 1.0 for f in FEATURES}
    X = prepare(cols, FEATURES, means, stds)
    labels = np.array(houses)
    thetas, losses = {}, {}
    for h in HOUSES:
        theta, losses[h] = gradient_descent(X, (labels == h).astype(float), algo)
        thetas[h] = theta.tolist()
    return {"features": FEATURES, "means": means, "stds": stds, "thetas": thetas, "loss": losses}


def check_model(model):
    """train() が作る形式でなければエラーメッセージ、正しければ None を返す。"""
    try:
        features = model["features"]
        ok = (all(isinstance(model[k][f], (int, float)) for k in ("means", "stds") for f in features)
              and all(len(model["thetas"][h]) == len(features) + 1 for h in HOUSES))
    except (KeyError, TypeError, IndexError):
        ok = False
    return None if ok else tr("weights file does not contain a trained model", "重みファイルに学習済みのモデルが入っていません")


def load_model(path):
    """logreg_train.py が保存したモデルを読み込む。読めなければ理由を表示して終了する。"""
    try:
        with open(path) as f:
            model = json.load(f)
    except (OSError, ValueError) as e:
        sys.exit(tr(f"error: cannot load weights: {e}", f"エラー: 重みを読み込めません: {e}"))
    if error := check_model(model):
        sys.exit(tr(f"error: {error}", f"エラー: {error}"))
    return model


def predict(model, cols):
    X = prepare(cols, model["features"], model["means"], model["stds"])
    scores = np.array([X @ np.array(model["thetas"][h]) for h in HOUSES])
    return [HOUSES[i] for i in scores.argmax(axis=0)]
