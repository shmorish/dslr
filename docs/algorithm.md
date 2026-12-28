# アルゴリズムの全体の流れ

成績から生徒の寮を当てるまでの処理を、順番に説明する。

## 全体像

```mermaid
flowchart TD
    subgraph explore[1. データを知る]
        train[(dataset_train.csv<br/>1600人)] --> describe[describe.py<br/>件数・平均・ばらつき・欠損を見る]
        train --> plots[histogram / scatter_plot / pair_plot<br/>寮を見分けられる科目を探す]
        plots --> features[使う10科目を決める]
    end
    subgraph learn[2. 学習する logreg_train.py]
        features --> prep[欠損を平均で補完し、標準化]
        prep --> gd[寮ごとに勾配降下<br/>2値分類器を4つ作る]
        gd --> weights[(weights.json<br/>重み・平均・標準偏差)]
    end
    subgraph infer[3. 予測する logreg_predict.py]
        test[(dataset_test.csv<br/>400人)] --> prep2[学習時の平均・標準偏差で<br/>同じ前処理]
        weights --> prep2
        prep2 --> score[4つの分類器でスコアを計算]
        score --> argmax[スコアが最大の寮を選ぶ]
        argmax --> houses[(houses.csv)]
    end
```

## 1. データを知る

### 数値で見る（`scripts/describe.py`）

CSV から数値の列を取り出し、欠損を除いて統計量を計算する。

| 統計量 | 意味 | 計算方法 |
|---|---|---|
| Count | 欠損を除いた件数 | 1件ずつ数える |
| Mean | 平均 | 合計 ÷ 件数 |
| Std | 平均からの散らばり | 平均との差の2乗を合計し、件数 − 1 で割って平方根を取る |
| Min / Max | 最小値・最大値 | 先頭から順に比べる |
| 25% / 50% / 75% | 小さい順に並べ、下から 25・50・75% の位置にある値（50% は中央値） | マージソートで並べ、位置が2つの値の間なら線形補間する |

ここで分かること:

- 科目ごとに値の大きさが違う（Std は Arithmancy が約16680、Divination が約4.2）→ 標準化が必要
- どの科目にも欠損がある → 補完が必要

### 図で見る（`scripts/histogram.py` / `scatter_plot.py` / `pair_plot.py`）

| 図 | 分かること | 特徴量の選択 |
|---|---|---|
| ヒストグラム | Arithmancy と Care of Magical Creatures は4寮の分布が重なる | 寮を見分ける手がかりにならないので除く |
| 散布図 | Astronomy と Defense Against the Dark Arts は一直線に並ぶ（相関 −1） | 同じ情報なので片方を除く |
| pair plot | 残りの科目は、寮ごとに点のかたまりが分かれる | 残りの10科目を使う |

## 2. 学習する（`scripts/logreg_train.py`）

### 2-1. 前処理

1. 使う10科目について、学習データの平均と標準偏差を求める
2. 欠損を平均で埋める。10科目のどれかが欠けている生徒は学習データに267人、test に70人いる。test の生徒は捨てると答えを出せないため、埋めて使う
3. `(値 − 平均) ÷ 標準偏差` で標準化し、どの科目も平均 0、標準偏差 1 前後にそろえる
4. 先頭に常に 1 の列（バイアス項）を足す

生徒1人は、11個の数値 `x = [1, x₁, …, x₁₀]` になる。

### 2-2. 確率を計算する式

```
z = θ₀ + θ₁x₁ + … + θ₁₀x₁₀     科目ごとに重み θ を掛けて足す
h = g(z) = 1 / (1 + e^(−z))    sigmoid で 0〜1 の確率にする
```

`z` の計算は線形回帰と同じ形をしている。線形回帰は `z` をそのまま予測値にするが、ロジスティック回帰は `z` を sigmoid に通し、「その寮である確率」として分類に使う。

### 2-3. 重みを決める（勾配降下）

良い重みとは、正解とのずれを表す損失 `J` を小さくする重みのこと。

```
J(θ) = −(1/m) Σ [ y log h + (1 − y) log(1 − h) ]    y はその寮なら 1、違えば 0
```

自信を持って間違えるほど、損失は大きくなる。

```mermaid
flowchart LR
    init[θ をすべて 0 にする] --> prob[全員の確率 h を計算]
    prob --> grad["勾配を計算<br/>(1/m) Σ (h − y) x"]
    grad --> update["θ を更新<br/>θ ← θ − α × 勾配"]
    update --> check{1000回<br/>繰り返した?}
    check -- いいえ --> prob
    check -- はい --> done[学習終了]
```

- 勾配は「θ を増やすと損失がどれだけ増えるか」を表すので、逆向きに動かせば損失が減る
- `α` は学習率で、1回に動かす幅を決める（既定は 0.5）
- 最初は θ がすべて 0 なので、全員の確率が 0.5、損失は log 2 ≒ 0.6931 になる。Gryffindor の分類器では、1000回の更新で 0.0451 まで下がる

### 2-4. 4つの寮に広げる（one-vs-all）

ロジスティック回帰が答えられるのは「その寮か、それ以外か」の2択なので、寮ごとに1つずつ、計4つの分類器を作る。生徒のデータは共通で、変わるのは正解 `y` の付け方だけ。

| 分類器 | y = 1 | y = 0 |
|---|---|---|
| Gryffindor | Gryffindor の327人 | 残りの1273人 |
| Hufflepuff | Hufflepuff の529人 | 残りの1071人 |
| Ravenclaw | Ravenclaw の443人 | 残りの1157人 |
| Slytherin | Slytherin の301人 | 残りの1299人 |

4組の重みと、前処理で使った平均・標準偏差を `weights.json` に保存する。

### 2-5. 勾配降下の3方式（ボーナス）

違うのは、1回の更新で何人分のデータを見るか。

| 方式 | 1回の更新で見る人数 | 学習率 | エポック数 | 更新回数（1寮あたり） |
|---|---|---|---|---|
| `batch`（既定） | 全員 | 0.5 | 1000 | 1000 |
| `minibatch` | 32人 | 0.1 | 100 | 5000 |
| `sgd` | 1人 | 0.01 | 20 | 32000 |

1エポックは、学習データ全員を1周すること。見る人数が少ないほど1回の更新は粗くなるが、1周で何度も更新できるので、少ないエポック数で済む。

## 3. 予測する（`scripts/logreg_predict.py`）

1. `weights.json` を読み込む
2. **学習時の**平均・標準偏差を使って、test データに同じ前処理をする。重みはその基準で学習したものなので、test で計算し直すと基準がずれる
3. 4つの分類器で `z` を計算する
4. `z` が最大の寮を答えにする。sigmoid は `z` が大きいほど大きくなるので、確率 `h` で比べても同じ寮になる
5. `houses.csv` に書き出す

### 例: test の先頭の生徒（Index 0）

Astronomy は 696.10 点なので、標準化すると `(696.10 − 39.80) ÷ 520.30 ≒ 1.26`。ほかの9科目も同じように変換し、4つの分類器に渡す。

| 分類器 | z | 確率 h |
|---|---|---|
| Gryffindor | −3.79 | 0.022 |
| **Hufflepuff** | **4.91** | **0.993** |
| Ravenclaw | −5.52 | 0.004 |
| Slytherin | −6.96 | 0.001 |

この計算は `uv run python scripts/explain_student.py datasets/dataset_test.csv weights.json 0` で図にできる（日本語の併記は `--ja`）。

最大は Hufflepuff なので、`houses.csv` には `0,Hufflepuff` と書かれる。4つの分類器は別々に学習しているため、確率の合計は 1 とは限らない。

## コードとの対応

| 処理 | 場所 |
|---|---|
| CSV の読み込み・欠損の判定 | `dslr/io.py` の `load_csv` / `numeric_columns` |
| 統計量 | `dslr/stats.py` |
| 使う科目 | `dslr/model.py` の `FEATURES` |
| 補完・標準化・バイアス項 | `dslr/model.py` の `prepare` |
| sigmoid・損失 | `dslr/model.py` の `sigmoid` / `log_loss` |
| 勾配降下（3方式） | `dslr/model.py` の `gradient_descent` / `ALGOS` |
| one-vs-all の学習 | `dslr/model.py` の `train` |
| 寮の決定 | `dslr/model.py` の `predict` |
