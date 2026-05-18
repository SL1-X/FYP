# Reranker Training History

- Last updated: `2026-05-18 10:27:40 +08`
- Source logs pattern: `logs/train_reranker_*_summary.json`
- Machine-readable CSV: `exports/reranker_training_history.csv`

## Run Summary

| Run | Base Model | Data | Sample | Negatives | Batch/GA | Train Loss (Last) | Val F1 | Test F1 |
|---|---|---|---:|---:|---:|---:|---:|---:|
| report_baseline_evalonly | `cross-encoder/ms-marco-MiniLM-L-6-v2` | `train-00000` | 0.2 | 2 | 4 / 2 | N/A (eval-only) | 0.0000 | 0.0000 |
| report_stage1 | `cross-encoder/ms-marco-MiniLM-L-6-v2` | `train-00000` | 0.2 | 2 | 1 / 8 | 0.146402 | 0.9277 | 0.9249 |
| report_stage2_fast | `exports/models/reranker_report_stage1` | `train-00001` | 0.2 | 2 | 4 / 2 | 0.138666 | 0.9347 | 0.9324 |
| report_stage3 | `exports/models/reranker_report_stage2_fast` | `train-00002` | 0.2 | 2 | 4 / 2 | 0.139213 | 0.9264 | 0.9257 |

## Ranking Metrics

| Run | Val MRR@10 | Val NDCG@10 | Test MRR@10 | Test NDCG@10 |
|---|---:|---:|---:|---:|
| report_baseline_evalonly | 1.0000 | 0.9984 | 1.0000 | 0.9988 |
| report_stage1 | 0.9967 | 0.9974 | 0.9947 | 0.9961 |
| report_stage2_fast | 0.9970 | 0.9978 | 0.9921 | 0.9942 |
| report_stage3 | 0.9945 | 0.9959 | 0.9935 | 0.9952 |

## Key Notes

- `report_stage2_fast` improves binary relevance quality vs `report_stage1`:
  - Val F1: `0.9277 -> 0.9347`
  - Test F1: `0.9249 -> 0.9324`
- `report_stage3` does not continue improving F1 (`Val/Test` both slightly down vs `report_stage2_fast`), so `report_stage2_fast` remains the best checkpoint.
- `report_baseline_evalonly` uses zero-shot threshold `0.5`, giving near-zero binary F1 (uncalibrated threshold), while ranking metrics stay high. For report conclusions, compare staged models primarily on the same training/eval protocol.
- Ranking quality remains very high (`MRR@10` and `NDCG@10` both around `0.99+`).
- These staged runs are sufficient as experimental evidence for the graduation report section.

## Source Files

- `report_baseline_evalonly` -> `logs/train_reranker_report_baseline_summary.json`
- `report_stage1` -> `logs/train_reranker_report_stage1_summary.json`
- `report_stage2_fast` -> `logs/train_reranker_report_stage2_fast_summary.json`
- `report_stage3` -> `logs/train_reranker_report_stage3_summary.json`
