import sys

import matplotlib.pyplot as plt

from dslr.io import HOUSES, load_houses, require_columns
from dslr.ja import ja, take_ja_flag
from dslr.plot import COLORS, bilingual, label, show_or_save

# Answer: Astronomy and Defense Against the Dark Arts (correlation -1: DADA = -Astronomy / 100).
X, Y = "Astronomy", "Defense Against the Dark Arts"


def main():
    take_ja_flag(sys.argv)
    if len(sys.argv) not in (2, 3):
        sys.exit("usage: scatter_plot.py dataset_train.csv [out.png] [--ja]")
    cols, houses = load_houses(sys.argv[1])
    require_columns(cols, [X, Y], sys.argv[1])
    for h in HOUSES:
        pts = [(x, y) for x, y, hh in zip(cols[X], cols[Y], houses)
               if hh == h and x is not None and y is not None]
        plt.scatter([p[0] for p in pts], [p[1] for p in pts], s=8, alpha=0.6, color=COLORS[h], label=label(h))
    plt.xlabel(label(X))
    plt.ylabel(label(Y))
    plt.title(bilingual(f"Similar features: {X} vs {Y}", f"似ている特徴量: {ja(X)} と {ja(Y)}", "\n"), fontsize=10)
    plt.tight_layout()
    plt.legend()
    show_or_save(plt, sys.argv)


if __name__ == "__main__":
    main()
