# Embedding Training History

- Last updated: `2026-05-18 02:25:15`
- Source logs pattern: `logs/train_embedding_from_parquet_*_summary.json`
- Machine-readable CSV: `exports/embedding_training_history.csv`

| Run | Train/Val/Test | Epoch | Batch | LR | Train Loss (Last) | Val Acc | Test Acc |
|---|---:|---:|---:|---:|---:|---:|---:|
| s0mini | 1000/200/200 | 1 | 32 | 2e-05 | 0.345200 | 0.8550 | 0.8350 |
| s1 | 5000/1000/1000 | 1 | 32 | 2e-05 | 0.322211 | 0.8420 | 0.8500 |
| s2 | 20000/2000/2000 | 1 | 32 | 2e-05 | 0.325769 | 0.8580 | 0.8615 |

## Similarity Breakdown

| Run | Val Pos Sim | Val Neg Sim | Test Pos Sim | Test Neg Sim |
|---|---:|---:|---:|---:|
| s0mini | 0.6531 | 0.4436 | 0.6431 | 0.4164 |
| s1 | 0.6771 | 0.4466 | 0.6782 | 0.4523 |
| s2 | 0.6829 | 0.4551 | 0.6777 | 0.4392 |

## Source Files

- `s0mini` -> `logs/train_embedding_from_parquet_s0mini_summary.json`
- `s1` -> `logs/train_embedding_from_parquet_s1_summary.json`
- `s2` -> `logs/train_embedding_from_parquet_s2_summary.json`
