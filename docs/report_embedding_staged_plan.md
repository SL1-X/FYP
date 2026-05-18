# Embedding 分阶段训练（可先写 Report）

## 1. 数据来源与预处理

- 原始文件：`Embedding/train-00000-of-00001.parquet`
- 原始规模：`100,231` 条（字段：`query`, `answer`）
- 转换脚本：`scripts/build_embedding_triplets_from_parquet.py`
- 转换输出：`exports/embedding_triplets_from_parquet_full.jsonl`

预处理与转换规则：

1. 清洗 `answer` 中引用标记（如 `[12]`）并标准化空白。
2. 过滤过短样本（默认 `<8` 词）。
3. 将 `answer` 截断到上限（默认 `220` 词）。
4. 自动构造 triplet：`query / positive / negative / split`。
5. 负样本优先采用 lexical hard negative，且保证 `positive != negative`。

转换统计（已完成）：

- 输入：`100,231`
- 清洗后可用：`100,200`
- 最终写出：`100,200`
- split：
  - train: `80,136`
  - val: `10,068`
  - test: `9,996`

## 2. 分阶段数据集

脚本：`scripts/make_staged_triplet_subsets.py`

已生成：

1. `exports/staged_datasets/embedding_triplets_s1.jsonl`
   - train/val/test = `5000/1000/1000`，总计 `7000`
2. `exports/staged_datasets/embedding_triplets_s2.jsonl`
   - train/val/test = `20000/2000/2000`，总计 `24000`
3. `exports/staged_datasets/embedding_triplets_s3.jsonl`
   - train/val/test = `50000/5000/5000`，总计 `60000`
4. `exports/staged_datasets/embedding_triplets_s0mini.jsonl`
   - train/val/test = `1000/200/200`，总计 `1400`

## 3. 训练配置（统一）

- 训练脚本：`scripts/train_embedding_model.py`
- 基座模型：`exports/models/embedding_6e149b78_seed_curated_v5_mnrl`
- loss：`MultipleNegativesRankingLoss`
- 建议参数：
  - epochs: `1`（先快速出报告）
  - batch_size: `32`
  - lr: `2e-5`

## 4. 分阶段实验命令

```bash
# S0-mini（最快，先出可写结果）
UV_CACHE_DIR=.uv_cache uv run python scripts/train_embedding_model.py \
  --dataset exports/staged_datasets/embedding_triplets_s0mini.jsonl \
  --output-dir exports/models/embedding_from_parquet_s0mini \
  --epochs 1 --batch-size 32 --learning-rate 2e-5 \
  --model-name exports/models/embedding_6e149b78_seed_curated_v5_mnrl

# S1
UV_CACHE_DIR=.uv_cache uv run python scripts/train_embedding_model.py \
  --dataset exports/staged_datasets/embedding_triplets_s1.jsonl \
  --output-dir exports/models/embedding_from_parquet_s1 \
  --epochs 1 --batch-size 32 --learning-rate 2e-5 \
  --model-name exports/models/embedding_6e149b78_seed_curated_v5_mnrl

# S2
UV_CACHE_DIR=.uv_cache uv run python scripts/train_embedding_model.py \
  --dataset exports/staged_datasets/embedding_triplets_s2.jsonl \
  --output-dir exports/models/embedding_from_parquet_s2 \
  --epochs 1 --batch-size 32 --learning-rate 2e-5 \
  --model-name exports/models/embedding_6e149b78_seed_curated_v5_mnrl

# S3
UV_CACHE_DIR=.uv_cache uv run python scripts/train_embedding_model.py \
  --dataset exports/staged_datasets/embedding_triplets_s3.jsonl \
  --output-dir exports/models/embedding_from_parquet_s3 \
  --epochs 1 --batch-size 32 --learning-rate 2e-5 \
  --model-name exports/models/embedding_6e149b78_seed_curated_v5_mnrl
```

## 5. 报告可用表格模板

| Stage | Train | Val | Test | Epoch | Batch | Val Pairwise Acc | Test Pairwise Acc | Avg Pos Sim (Val) | Avg Neg Sim (Val) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| S0-mini | 1000 | 200 | 200 | 1 | 32 | 待填 | 待填 | 待填 | 待填 |
| S1 | 5000 | 1000 | 1000 | 1 | 32 | 待填 | 待填 | 待填 | 待填 |
| S2 | 20000 | 2000 | 2000 | 1 | 32 | 待填 | 待填 | 待填 | 待填 |
| S3 | 50000 | 5000 | 5000 | 1 | 32 | 待填 | 待填 | 待填 | 待填 |

## 6. 可直接写在 Report 的文字

“为缩短单次训练时长并提升实验可复现性，本研究将 100,200 条 triplet 数据按阶段切分为 S0-mini/S1/S2/S3 四组，采用同一基座模型与超参数进行逐步扩容训练。该策略可在较短时间内先获得阶段性指标用于报告撰写，再通过更大数据规模验证性能随数据量增长的趋势。”
