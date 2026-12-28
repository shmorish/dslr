import json
import sys

from dslr.io import HOUSES, load_houses
from dslr.ja import ja, ljust, take_ja_flag, tr
from dslr.model import ALGOS, predict, train


def main():
    take_ja_flag(sys.argv)
    usage = f"usage: logreg_train.py dataset_train.csv [{'|'.join(ALGOS)}] [--ja]"
    if len(sys.argv) not in (2, 3) or (len(sys.argv) == 3 and sys.argv[2] not in ALGOS):
        sys.exit(usage)
    algo = sys.argv[2] if len(sys.argv) == 3 else "batch"
    cols, houses = load_houses(sys.argv[1])
    keep = [i for i, h in enumerate(houses) if h in HOUSES]
    cols = {f: [v[i] for i in keep] for f, v in cols.items()}
    houses = [houses[i] for i in keep]
    model = train(cols, houses, algo)
    for h, history in model["loss"].items():
        name = f"{h:<11}" + tr(" ", ljust(ja(h), 17))
        curve = " -> ".join(f"{j:.4f}" for _, j in history)
        print(f"{name}{tr('loss', 'loss 損失')} {curve}  ({tr('epochs', 'epochs エポック数')} {history[-1][0]})")
    with open("weights.json", "w") as f:
        json.dump(model, f, indent=2)
    acc = sum(p == h for p, h in zip(predict(model, cols), houses)) / len(houses)
    print(f"[{algo}] weights saved to weights.json (training accuracy {acc:.4f})")
    if tr("", "ja"):
        print(f"重みを weights.json に保存しました（学習データの正解率 {acc:.2%}）")


if __name__ == "__main__":
    main()
