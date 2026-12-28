import sys

from dslr.io import load_csv, numeric_columns
from dslr.ja import ljust, rjust, take_ja_flag, tr, width
from dslr.stats import STATS, describe, maximum


def main():
    take_ja_flag(sys.argv)
    if len(sys.argv) != 2:
        sys.exit("usage: describe.py dataset.csv [--ja]")
    header, rows = load_csv(sys.argv[1])
    table = describe(numeric_columns(header, rows, pandas_like=True))
    if not table:
        sys.exit(tr("error: no numerical features", "エラー: 数値の列がありません"))
    stats = [s for s, _ in STATS] + ["Missing"]
    cells = {n: [f"{table[n][s]:.6f}" for s in stats] for n in table}
    widths = {n: maximum([width(tr(n))] + [len(c) for c in cells[n]]) + 2 for n in table}
    left = maximum([width(tr(s)) for s in stats]) + 1
    print(" " * left + "".join(rjust(tr(n), w) for n, w in widths.items()))
    for i, stat in enumerate(stats):
        print(ljust(tr(stat), left) + "".join(cells[n][i].rjust(w) for n, w in widths.items()))


if __name__ == "__main__":
    main()
