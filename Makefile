TRAIN := datasets/dataset_train.csv
TEST  := datasets/dataset_test.csv
RUN   := uv run python
# options: JA=1, ALGO=batch|minibatch|sgd, I=<student Index>, DATA=test|train
ALGO  ?= batch
I     ?= 0
DATA  ?= test
FLAGS := $(if $(JA),--ja)

.DEFAULT_GOAL := help
.PHONY: help all describe histogram scatter pair train predict explain test clean

help: ## コマンドの一覧を表示
	@awk -F ':.*## ' '/^[a-z]+:.*## / {printf "  make %-10s %s\n", $$1, $$2}' $(MAKEFILE_LIST)
	@echo ""
	@echo "  JA=1 を付けると日本語も表示   例: make describe JA=1"

all: describe histogram scatter pair train predict ## 評価の順に、describe から predict まで全部実行

describe: ## 統計量を表示
	$(RUN) scripts/describe.py $(TRAIN) $(FLAGS)

histogram: ## 4寮で成績分布が均質な科目
	$(RUN) scripts/histogram.py $(TRAIN) $(FLAGS)

scatter: ## 似ている2つの特徴量
	$(RUN) scripts/scatter_plot.py $(TRAIN) $(FLAGS)

pair: ## 学習に使う特徴量
	$(RUN) scripts/pair_plot.py $(TRAIN) $(FLAGS)

train: ## 学習して weights.json を作る（例: make train ALGO=sgd）
	$(RUN) scripts/logreg_train.py $(TRAIN) $(ALGO) $(FLAGS)

# only when missing, so predict and explain keep the weights of the last make train
weights.json:
	$(RUN) scripts/logreg_train.py $(TRAIN) $(ALGO) $(FLAGS)

predict: weights.json ## 予測して houses.csv を作る
	$(RUN) scripts/logreg_predict.py $(TEST) weights.json $(FLAGS)

explain: weights.json ## 生徒1人の判定過程を図にする（例: make explain I=184 DATA=train）
	$(RUN) scripts/explain_student.py datasets/dataset_$(DATA).csv weights.json $(I) $(FLAGS)

test: ## テストを実行
	uv run pytest

clean: ## 生成物とキャッシュを削除
	rm -f weights.json houses.csv histogram.png scatter_plot.png pair_plot.png explain_student.png
	rm -rf .pytest_cache __pycache__ dslr/__pycache__ scripts/__pycache__ tests/__pycache__
