import sys
from pathlib import Path

import matplotlib
from matplotlib import font_manager

from dslr import ja as lang
from dslr.ja import ja, tr

COLORS = {"Gryffindor": "red", "Hufflepuff": "gold", "Ravenclaw": "blue", "Slytherin": "green"}

# 順に macOS、Linux、devcontainer（fonts-ipafont-gothic）、Windows のフォント
JA_FONTS = ["Hiragino Sans", "Noto Sans CJK JP", "IPAGothic", "Yu Gothic"]
JA_FONT = next((f for f in JA_FONTS if f in font_manager.get_font_names()), None)
if JA_FONT:
    matplotlib.rcParams["font.family"] = ["DejaVu Sans", JA_FONT]


def bilingual(en, japanese, sep=" "):
    """英語を返す。--ja があり、日本語を描けるフォントもあれば日本語を併記する。"""
    return f"{en}{sep}{japanese}" if lang.enabled and JA_FONT and japanese else en


def label(name, sep=" "):
    return bilingual(name, ja(name), sep)


def by_house(values, houses, house):
    return [v for v, h in zip(values, houses) if h == house and v is not None]


def show_or_save(plt, argv):
    """argv[2] があればそこに保存し、なければ画面に表示する。画面がない環境では <スクリプト名>.png に保存する。"""
    if lang.enabled and not JA_FONT:
        print("warning: no Japanese font found, the plot stays in English", file=sys.stderr)
    if len(argv) <= 2 and plt.get_backend().lower() != "agg":
        plt.show()
        return
    out = argv[2] if len(argv) > 2 else Path(argv[0]).stem + ".png"
    plt.savefig(out, dpi=200)
    print(f"plot saved to {out}" + tr("", "（グラフを保存しました）"))
