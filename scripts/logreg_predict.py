import csv
import sys

from dslr.io import load_csv, numeric_columns, require_columns
from dslr.ja import take_ja_flag, tr
from dslr.model import load_model, predict


def main():
    take_ja_flag(sys.argv)
    if len(sys.argv) != 3:
        sys.exit("usage: logreg_predict.py dataset_test.csv weights.json [--ja]")
    header, rows = load_csv(sys.argv[1])
    model = load_model(sys.argv[2])
    cols = numeric_columns(header, rows)
    require_columns(cols, model["features"], sys.argv[1])
    index = header.index("Index") if "Index" in header else None
    with open("houses.csv", "w", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["Index", "Hogwarts House"])
        for i, (row, house) in enumerate(zip(rows, predict(model, cols))):
            w.writerow([row[index] if index is not None else i, house])
    print(tr("predictions saved to houses.csv", "予測結果を houses.csv に保存しました"))


if __name__ == "__main__":
    main()
