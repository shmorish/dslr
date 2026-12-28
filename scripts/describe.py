import sys

from dslr.io import load_csv, numeric_columns
from dslr.ja import ja, ljust, rjust, take_ja_flag, width
from dslr.stats import STATS, describe, maximum


def main():
    take_ja_flag(sys.argv)
    if len(sys.argv) != 2:
        sys.exit("usage: describe.py dataset.csv [--ja]")
    header, rows = load_csv(sys.argv[1])
    table = describe(numeric_columns(header, rows, pandas_like=True))
    if not table:
        sys.exit("error: no numerical features")
    stats = [s for s, _ in STATS] + ["Missing"]
    cells = {n: [f"{table[n][s]:.6f}" for s in stats] for n in table}
    widths = {n: maximum([len(n), width(ja(n))] + [len(c) for c in cells[n]]) + 2 for n in table}
    names = [ljust(s, 8) + ja(s) for s in stats]
    left = maximum([width(n) for n in names])
    print(" " * left + "".join(n.rjust(w) for n, w in widths.items()))
    if ja("Index"):
        print(" " * left + "".join(rjust(ja(n), w) for n, w in widths.items()))
    for i, name in enumerate(names):
        print(ljust(name, left) + "".join(cells[n][i].rjust(w) for n, w in widths.items()))


if __name__ == "__main__":
    main()
