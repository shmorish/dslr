import csv
import math
import sys

from dslr.ja import tr

HOUSES = ["Gryffindor", "Hufflepuff", "Ravenclaw", "Slytherin"]


def load_csv(path):
    """(ヘッダー, 行のリスト) を返す。読めなければ理由を表示して終了する。"""
    try:
        with open(path, newline="") as f:
            rows = list(csv.reader(f))
    except (OSError, UnicodeDecodeError, csv.Error) as e:
        sys.exit(tr(f"error: cannot read {path}: {e}", f"エラー: {path} を読み込めません: {e}"))
    if not rows:
        sys.exit(tr(f"error: {path} is empty", f"エラー: {path} は空です"))
    return rows[0], rows[1:]


def to_float(s):
    try:
        return float(s)
    except ValueError:
        return None


def is_missing(cell):
    """空欄・nan・inf は使える値がないので欠損とみなす。"""
    if cell == "":
        return True
    f = to_float(cell)
    return f is not None and not math.isfinite(f)


def numeric_columns(header, rows, pandas_like=False):
    """欠損以外がすべて数値の列を {列名: [float|None]} で返す。

    既定では特徴量だけを返す。pandas_like を指定すると、pandas.read_csv(...).describe() と
    同じように Index と空欄だけの列も含める。
    """
    cols = {}
    for j, name in enumerate(header):
        if name == "Index" and not pandas_like:
            continue
        cells = [r[j] if j < len(r) else "" for r in rows]
        present = [c for c in cells if not is_missing(c)]
        if (present or pandas_like) and all(to_float(c) is not None for c in present):
            cols[name] = [None if is_missing(c) else to_float(c) for c in cells]
    return cols


def load_houses(path):
    """寮のラベルがあるデータから (数値の列, 各行の寮) を返す。"""
    header, rows = load_csv(path)
    if "Hogwarts House" not in header:
        sys.exit(tr(f"error: {path} has no 'Hogwarts House' column", f"エラー: {path} に寮の列（Hogwarts House）がありません"))
    j = header.index("Hogwarts House")
    houses = [r[j] for r in rows]
    if not any(h in HOUSES for h in houses):
        sys.exit(tr(f"error: {path} has no house labels", f"エラー: {path} に寮のラベルがありません"))
    return numeric_columns(header, rows), houses


def require_columns(cols, names, path):
    missing = [n for n in names if n not in cols]
    if missing:
        sys.exit(tr(f"error: {path} is missing numeric columns {missing}", f"エラー: {path} に必要な数値の列がありません: {missing}"))
