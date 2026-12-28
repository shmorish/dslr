"""Japanese names shown next to the English ones in script output."""
from unicodedata import east_asian_width

JA = {
    # describe rows
    "Count": "件数", "Mean": "平均", "Std": "標準偏差", "Min": "最小値", "25%": "第1四分位数",
    "50%": "中央値", "75%": "第3四分位数", "Max": "最大値", "Var": "分散", "Range": "範囲",
    "IQR": "四分位範囲", "Skew": "歪度", "Missing": "欠損数",
    # dataset columns
    "Index": "通し番号", "Hogwarts House": "寮", "Arithmancy": "数占い", "Astronomy": "天文学",
    "Herbology": "薬草学", "Defense Against the Dark Arts": "闇の魔術に対する防衛術",
    "Divination": "占い学", "Muggle Studies": "マグル学", "Ancient Runes": "古代ルーン文字",
    "History of Magic": "魔法史", "Transfiguration": "変身術", "Potions": "魔法薬学",
    "Care of Magical Creatures": "魔法生物飼育学", "Charms": "呪文学", "Flying": "飛行術",
    # houses
    "Gryffindor": "グリフィンドール", "Hufflepuff": "ハッフルパフ",
    "Ravenclaw": "レイブンクロー", "Slytherin": "スリザリン",
}


def ja(name):
    return JA.get(name, "")


def width(s):
    """Terminal columns used by s; full-width characters take two."""
    n = 0
    for c in s:
        n += 2 if east_asian_width(c) in "WF" else 1
    return n


def ljust(s, w):
    return s + " " * (w - width(s))


def rjust(s, w):
    return " " * (w - width(s)) + s
