import sys

import matplotlib.pyplot as plt

from dslr.io import HOUSES, load_houses
from dslr.ja import ja, take_ja_flag
from dslr.model import FEATURES
from dslr.plot import COLORS, bilingual, by_house, label, show_or_save

# Features kept for logistic regression (dslr.model.FEATURES): drop Arithmancy and Care of Magical
# Creatures (houses indistinguishable) and Defense Against the Dark Arts (duplicate of Astronomy).
# Kept features get black axis labels, dropped ones gray.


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
                ax.set_xlabel(bilingual(xname[:12], ja(xname), "\n"), fontsize=5, color="black" if xname in FEATURES else "gray")
            if j == 0:
                ax.set_ylabel(bilingual(yname[:12], ja(yname), "\n"), fontsize=5, color="black" if yname in FEATURES else "gray")
    fig.legend(handles=[plt.Line2D([], [], marker="o", ls="", color=COLORS[h], label=label(h)) for h in HOUSES],
               loc="upper center", ncol=4, bbox_to_anchor=(0.5, 0.945))
    fig.suptitle(bilingual("Features for logistic regression: black labels (gray = dropped)",
                           "ロジスティック回帰に使う特徴量: 黒いラベル（グレーは除外）", "\n"), fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    show_or_save(plt, sys.argv)


if __name__ == "__main__":
    main()
