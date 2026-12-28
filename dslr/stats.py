def count(xs):
    """件数（Count）。1件ずつ数える。"""
    n = 0
    for _ in xs:
        n += 1
    return n


def mean(xs):
    """平均（Mean）。合計 ÷ 件数。"""
    total = 0.0
    for x in xs:
        total += x
    return total / count(xs)


def var(xs):
    """分散（Var）。平均との差の2乗を合計し、件数 − 1 で割る（標本分散。pandas と同じ）。"""
    m = mean(xs)
    total = 0.0
    for x in xs:
        total += (x - m) ** 2
    return total / (count(xs) - 1)


def std(xs):
    """標準偏差（Std）。平均からの散らばり。分散の平方根なので、元のデータと同じ単位になる。"""
    return var(xs) ** 0.5


def minimum(xs):
    """最小値（Min）。先頭から順に比べ、より小さい値が出たら置き換える。"""
    lo = xs[0]
    for x in xs:
        if x < lo:
            lo = x
    return lo


def maximum(xs):
    """最大値（Max）。先頭から順に比べ、より大きい値が出たら置き換える。"""
    hi = xs[0]
    for x in xs:
        if x > hi:
            hi = x
    return hi


def sort(xs):
    """小さい順に並べる（マージソート）。半分ずつに分けて並べ、小さいほうから順に合わせる。

    元のリストは変えず、新しいリストを返す。
    """
    n = count(xs)
    if n <= 1:
        return list(xs)
    left, right = sort(xs[:n // 2]), sort(xs[n // 2:])
    nl, nr = count(left), count(right)
    out, i, j = [], 0, 0
    while i < nl and j < nr:
        if left[i] <= right[j]:
            out.append(left[i])
            i += 1
        else:
            out.append(right[j])
            j += 1
    return out + left[i:] + right[j:]


def percentile(xs, p):
    """パーセンタイル。小さい順に並べたとき、下から p% の位置にある値。

    25% / 50% / 75% が四分位数で、50% は中央値。
    位置が2つの値の間なら線形補間する（numpy / pandas の既定と同じ）。
    """
    s = sort(xs)
    n = count(s)
    k = (n - 1) * p / 100  # p% の位置。小数になることもある
    lo = int(k)
    hi = lo + 1 if lo + 1 < n else lo
    return s[lo] + (s[hi] - s[lo]) * (k - lo)


def skew(xs):
    """歪度（Skew）。分布の左右の偏り。0 なら左右対称、正なら右に、負なら左に裾が長い。"""
    m, s = mean(xs), std(xs)
    return mean([((x - m) / s) ** 3 for x in xs])


STATS = [
    # 課題で必須の項目
    ("Count", count),
    ("Mean", mean),
    ("Std", std),
    ("Min", minimum),
    ("25%", lambda xs: percentile(xs, 25)),
    ("50%", lambda xs: percentile(xs, 50)),
    ("75%", lambda xs: percentile(xs, 75)),
    ("Max", maximum),
    # ボーナスの項目
    ("Var", var),
    ("Range", lambda xs: maximum(xs) - minimum(xs)),  # 範囲: 最大値 − 最小値
    ("IQR", lambda xs: percentile(xs, 75) - percentile(xs, 25)),  # 四分位範囲: 中央の半分が収まる幅
    ("Skew", skew),
]


def describe(cols):
    """{特徴量: {統計量: 値}} を返す。値が少なすぎて計算できない統計量は NaN にする。"""
    table = {}
    for name, values in cols.items():
        xs = [v for v in values if v is not None]
        table[name] = {"Missing": float(count(values) - count(xs))}
        for stat, fn in STATS:
            try:
                table[name][stat] = float(fn(xs))
            except (ZeroDivisionError, IndexError):
                table[name][stat] = float("nan")
    return table
