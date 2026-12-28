import sys

import matplotlib.pyplot as plt

from dslr.io import HOUSES, load_houses
from dslr.ja import JA, take_ja_flag
from dslr.model import FEATURES
from dslr.plot import COLORS, by_house, show_or_save, text

# ロジスティック回帰に使う特徴量は dslr.model.FEATURES。寮を見分けられない Arithmancy と
# Care of Magical Creatures、Astronomy と重複する Defense Against the Dark Arts を除いている。
# 使う特徴量は黒、除いた特徴量はグレーの軸ラベルで示す。


def main():
    take_ja_flag(sys.argv)
    if len(sys.argv) not in (2, 3):
        sys.exit("usage: pair_plot.py dataset_train.csv [out.png] [--ja]")
    cols, houses = load_houses(sys.argv[1])
    names = list(cols)
    n = len(names)
    fig, axes = plt.subplots(n, n, figsize=(12, 12))
    for i, yname in enumerate(names):
        for j, xname in enumerate(names):
            ax = axes[i][j]
            for h in HOUSES:
                if i == j:
                    ax.hist(by_house(cols[xname], houses, h), bins=20, alpha=0.5, color=COLORS[h])
                else:
                    pts = [(x, y) for x, y, hh in zip(cols[xname], cols[yname], houses)
                           if hh == h and x is not None and y is not None]
                    ax.scatter([p[0] for p in pts], [p[1] for p in pts], s=1, alpha=0.5, color=COLORS[h])
            ax.set_xticks([])
            ax.set_yticks([])
            if i == n - 1:
                ax.set_xlabel(text(xname[:12], JA.get(xname)), fontsize=6, color="black" if xname in FEATURES else "gray")
            if j == 0:
                ax.set_ylabel(text(yname[:12], JA.get(yname)), fontsize=6, color="black" if yname in FEATURES else "gray")
    fig.legend(handles=[plt.Line2D([], [], marker="o", ls="", color=COLORS[h], label=text(h)) for h in HOUSES],
               loc="upper center", ncol=4, bbox_to_anchor=(0.5, 0.96))
    fig.suptitle(text("Features for logistic regression: black labels (gray = dropped)",
                      "ロジスティック回帰に使う特徴量: 黒いラベル（グレーは除外）"))
    fig.tight_layout(rect=(0, 0, 1, 0.955))
    show_or_save(plt, sys.argv)


if __name__ == "__main__":
    main()
