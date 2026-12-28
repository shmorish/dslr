import sys

import matplotlib.pyplot as plt

from dslr.io import HOUSES, load_houses
from dslr.ja import take_ja_flag
from dslr.plot import COLORS, by_house, show_or_save, text

# 答え: Arithmancy と Care of Magical Creatures。4寮の分布がほぼ重なる。
HOMOGENEOUS = ["Arithmancy", "Care of Magical Creatures"]


def main():
    take_ja_flag(sys.argv)
    if len(sys.argv) not in (2, 3):
        sys.exit("usage: histogram.py dataset_train.csv [out.png] [--ja]")
    cols, houses = load_houses(sys.argv[1])
    fig, axes = plt.subplots(4, 4, figsize=(16, 12))
    for ax, name in zip(axes.flat, cols):
        for h in HOUSES:
            ax.hist(by_house(cols[name], houses, h), bins=25, alpha=0.5, color=COLORS[h], label=text(h))
        ax.set_title(text(name), color="black" if name in HOMOGENEOUS else "gray", fontsize=9)
    for ax in list(axes.flat)[len(cols):]:
        ax.axis("off")
    axes.flat[0].legend(fontsize=7)
    answer = " / ".join(text(n) for n in HOMOGENEOUS)
    fig.suptitle(text(f"Homogeneous score distribution across houses: {answer}", f"4寮で成績分布が均質な科目: {answer}"))
    fig.tight_layout()
    show_or_save(plt, sys.argv)


if __name__ == "__main__":
    main()
