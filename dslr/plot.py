import sys
from pathlib import Path

import matplotlib
from matplotlib import font_manager

from dslr import ja as lang
from dslr.ja import ja, tr

COLORS = {"Gryffindor": "red", "Hufflepuff": "gold", "Ravenclaw": "blue", "Slytherin": "green"}

# macOS, Linux, devcontainer (fonts-ipafont-gothic), Windows
JA_FONTS = ["Hiragino Sans", "Noto Sans CJK JP", "IPAGothic", "Yu Gothic"]
JA_FONT = next((f for f in JA_FONTS if f in font_manager.get_font_names()), None)
if JA_FONT:
    matplotlib.rcParams["font.family"] = ["DejaVu Sans", JA_FONT]


def bilingual(en, japanese, sep=" "):
    """English, plus Japanese with --ja when a font can draw it."""
    return f"{en}{sep}{japanese}" if lang.enabled and JA_FONT and japanese else en


def label(name, sep=" "):
    return bilingual(name, ja(name), sep)


def by_house(values, houses, house):
    return [v for v, h in zip(values, houses) if h == house and v is not None]


def show_or_save(plt, argv):
    """Save to argv[2] when given, else show; without a display save <script>.png instead."""
    if lang.enabled and not JA_FONT:
        print("warning: no Japanese font found, the plot stays in English", file=sys.stderr)
    if len(argv) <= 2 and plt.get_backend().lower() != "agg":
        plt.show()
        return
    out = argv[2] if len(argv) > 2 else Path(argv[0]).stem + ".png"
    plt.savefig(out, dpi=200)
    print(f"plot saved to {out}" + tr("", "（グラフを保存しました）"))
