from pathlib import Path

import matplotlib
from matplotlib import font_manager

from dslr.ja import ja

COLORS = {"Gryffindor": "red", "Hufflepuff": "gold", "Ravenclaw": "blue", "Slytherin": "green"}

# macOS, Linux, devcontainer (fonts-ipafont-gothic), Windows
JA_FONTS = ["Hiragino Sans", "Noto Sans CJK JP", "IPAGothic", "Yu Gothic"]
JA_FONT = next((f for f in JA_FONTS if f in font_manager.get_font_names()), None)
if JA_FONT:
    matplotlib.rcParams["font.family"] = ["DejaVu Sans", JA_FONT]


def bilingual(en, japanese, sep=" "):
    """English plus Japanese, or English alone when no font can draw Japanese."""
    return f"{en}{sep}{japanese}" if JA_FONT and japanese else en


def label(name, sep=" "):
    return bilingual(name, ja(name), sep)


def by_house(values, houses, house):
    return [v for v, h in zip(values, houses) if h == house and v is not None]


def show_or_save(plt, argv):
    """Save to argv[2] when given, else show; without a display save <script>.png instead."""
    if len(argv) <= 2 and plt.get_backend().lower() != "agg":
        plt.show()
        return
    out = argv[2] if len(argv) > 2 else Path(argv[0]).stem + ".png"
    plt.savefig(out, dpi=200)
    print(f"plot saved to {out}（グラフを保存しました）")
