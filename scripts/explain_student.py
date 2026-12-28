import sys

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap

from dslr.io import HOUSES, load_csv, numeric_columns, require_columns
from dslr.ja import take_ja_flag, tr
from dslr.model import load_model, prepare, sigmoid
from dslr.plot import COLORS, show_or_save, text

DIVERGING = LinearSegmentedColormap.from_list("against_for", ["#c2701c", "#f0f0ee", "#6a4fb3"])


def find_student(header, rows, index):
    """Index 列が index の生徒の行番号を返す。Index 列がなければ行番号で探す。"""
    ids = [r[header.index("Index")] for r in rows] if "Index" in header else [str(i) for i in range(len(rows))]
    if index not in ids:
        sys.exit(tr(f"error: no student with Index {index}", f"エラー: 通し番号 {index} の生徒はいません"))
    return ids.index(index)


def summary(tr, index, house, h, actual):
    """判定結果の1行。画面には tr、グラフには text を渡して使う。"""
    en, japanese = f"Student {index}: {house} (h = {h:.3f})", f"生徒 {index}: {tr(house)}（h = {h:.3f}）"
    if actual:
        en, japanese = f"{en}, actual: {actual}", f"{japanese} 実際の寮: {tr(actual)}"
    return tr(en, japanese)


def main():
    take_ja_flag(sys.argv)
    if len(sys.argv) not in (4, 5):
        sys.exit("usage: explain_student.py dataset.csv weights.json index [out.png] [--ja]")
    header, rows = load_csv(sys.argv[1])
    model = load_model(sys.argv[2])
    cols = numeric_columns(header, rows)
    features = model["features"]
    require_columns(cols, features, sys.argv[1])
    i = find_student(header, rows, sys.argv[3])

    # predict() と同じ計算を、科目ごとの内訳が分かる形で行う
    x = prepare(cols, features, model["means"], model["stds"])[i]
    parts = np.array([x * model["thetas"][h] for h in HOUSES])
    z = parts.sum(axis=1)
    p = sigmoid(z)
    best = z.argmax()
    actual = rows[i][header.index("Hogwarts House")] if "Hogwarts House" in header else ""

    fig = plt.figure(figsize=(15, 11))
    grid = fig.add_gridspec(3, 2, height_ratios=[1, 1.1, 1.3], hspace=0.55, wspace=0.3,
                            left=0.12, right=0.97, top=0.88, bottom=0.06)
    title = summary(tr, sys.argv[3], HOUSES[best], p[best], actual)
    fig.suptitle(summary(text, sys.argv[3], HOUSES[best], p[best], actual), fontsize=15)

    # 1. 標準化した成績。下のヒートマップと科目の位置をそろえる
    ax = fig.add_subplot(grid[0, :])
    ax.bar(range(1, len(x)), x[1:], width=0.55, color="#6b7280")
    for j, v in enumerate(x[1:], 1):
        ax.annotate(f"{v:+.2f}", (j, v), (0, 4 if v >= 0 else -4), textcoords="offset points",
                    ha="center", va="bottom" if v >= 0 else "top", fontsize=9)
    ax.axhline(0, color="#374151", lw=0.8)
    ax.set_xlim(-0.5, len(x) + 0.5)
    ax.margins(y=0.2)
    raw = [cols[f][i] for f in features]
    ax.set_xticks(range(1, len(x)), [text(f) + "\n" + (text("missing", "欠損") if v is None else f"{v:.2f}")
                                     for f, v in zip(features, raw)], fontsize=8.5)
    ax.set_title(text("1. Score of each course, standardized: x = (score - mean) / std",
                      "1. 成績を標準化: x = (点数 − 平均) ÷ 標準偏差（欠損は平均で補完）"), loc="left", fontsize=11)

    # 2. 各科目が各寮の判定に与えた影響
    ax = fig.add_subplot(grid[1, :])
    limit = np.abs(parts).max()
    ax.imshow(parts, cmap=DIVERGING, vmin=-limit, vmax=limit, aspect="auto")
    for r in range(len(HOUSES)):
        for c in range(len(x)):
            v = round(parts[r, c], 2) + 0.0  # + 0.0 で -0.0 を 0.0 に直す
            ax.text(c, r, f"{v:+.2f}", ha="center", va="center", fontsize=9,
                    color="white" if abs(v) > 0.8 * limit else "black")
        ax.text(len(x), r, f"{z[r]:+.2f}", ha="center", va="center", fontsize=12,
                bbox={"fc": "none", "ec": "black"} if r == best else None)
    ax.set_xlim(-0.5, len(x) + 0.5)
    ax.set_xticks(range(len(x) + 1), [text("bias", "切片")] + [text(f) for f in features]
                  + [text("z = sum", "合計 z")], fontsize=8.5)
    ax.set_yticks(range(len(HOUSES)), [text(h) for h in HOUSES])
    ax.set_title(text("2. Weight × x: purple pushes towards the house, orange away from it",
                      "2. 重み × x（紫はその寮らしい、橙はその寮らしくない）"), loc="left", fontsize=11)

    # 3. z を確率に変換
    ax = fig.add_subplot(grid[2, 0])
    edge = max(6, np.abs(z).max() + 1)
    curve = np.linspace(-edge, edge, 300)
    ax.plot(curve, sigmoid(curve), color="#9ca3af", lw=2, zorder=1)
    for h, zi, pi in zip(HOUSES, z, p):
        ax.scatter(zi, pi, s=90, color=COLORS[h], edgecolor="black", zorder=2, label=text(h))
    ax.legend(loc="center left" if z[best] > 0 else "upper left", fontsize=9)
    ax.set_xlabel("z")
    ax.set_ylabel("h = 1 / (1 + e^(-z))")
    ax.set_title(text("3. Sigmoid turns z into a probability", "3. sigmoid で z を確率に変換"), loc="left", fontsize=11)

    # 4. 確率が最大の寮を選ぶ
    ax = fig.add_subplot(grid[2, 1])
    ax.barh(range(len(HOUSES)), p, height=0.5, color=[COLORS[h] for h in HOUSES], edgecolor="black", lw=0.5)
    for r, pi in enumerate(p):
        ax.text(pi + 0.015, r, f"{pi:.3f}", va="center", fontsize=11,
                bbox={"fc": "none", "ec": "black"} if r == best else None)
    ax.set_yticks(range(len(HOUSES)), [text(h) for h in HOUSES])
    ax.invert_yaxis()
    ax.set_xlim(0, 1.15)
    ax.set_xticks([0, 0.25, 0.5, 0.75, 1])
    ax.set_title(text("4. The highest one wins", "4. 確率が最大の寮を選ぶ"), loc="left", fontsize=11)

    for ax in fig.axes:
        ax.spines[["top", "right"]].set_visible(False)
    print(title)
    show_or_save(plt, [sys.argv[0], sys.argv[1], *sys.argv[4:]])


if __name__ == "__main__":
    main()
