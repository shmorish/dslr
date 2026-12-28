import csv
import json
import sys

from dslr.io import load_csv, numeric_columns, require_columns
from dslr.ja import take_ja_flag, tr
from dslr.model import check_model, predict


def main():
    take_ja_flag(sys.argv)
    if len(sys.argv) != 3:
        sys.exit("usage: logreg_predict.py dataset_test.csv weights.json [--ja]")
    header, rows = load_csv(sys.argv[1])
    try:
        with open(sys.argv[2]) as f:
            model = json.load(f)
    except (OSError, ValueError) as e:
        sys.exit(f"error: cannot load weights: {e}")
    if error := check_model(model):
        sys.exit(f"error: {error}")
    cols = numeric_columns(header, rows)
    require_columns(cols, model["features"], sys.argv[1])
    index = header.index("Index") if "Index" in header else None
    with open("houses.csv", "w", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["Index", "Hogwarts House"])
        for i, (row, house) in enumerate(zip(rows, predict(model, cols))):
            w.writerow([row[index] if index is not None else i, house])
    print("predictions saved to houses.csv" + tr("", "（予測結果を保存しました）"))


if __name__ == "__main__":
    main()
