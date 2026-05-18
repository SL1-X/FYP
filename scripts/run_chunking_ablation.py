#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
import subprocess
import sys
from collections import defaultdict
from pathlib import Path
from statistics import mean, pstdev
from typing import Any

ROOT_DIR = Path(__file__).resolve().parent.parent

PROFILES = {
    "A": {"chunk_size": 480, "chunk_overlap": 60},
    "B": {"chunk_size": 640, "chunk_overlap": 80},
    "C": {"chunk_size": 820, "chunk_overlap": 120},
}
STRATEGIES = ["blind", "structure"]


def _run_cmd(cmd: list[str]) -> None:
    print("$", " ".join(cmd))
    subprocess.run(cmd, cwd=str(ROOT_DIR), check=True)


def _load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _aggregate_stats(rows: list[dict[str, Any]]) -> dict[str, Any]:
    recalls = [float(r["avg_recall"] or 0.0) for r in rows]
    mrrs = [float(r["avg_mrr"] or 0.0) for r in rows]
    ndcgs = [float(r["avg_ndcg"] or 0.0) for r in rows]
    hit_rates = [float(r["hit_rate"] or 0.0) for r in rows]
    return {
        "runs": len(rows),
        "avg_recall_mean": round(mean(recalls), 4) if recalls else None,
        "avg_recall_std": round(pstdev(recalls), 4) if len(recalls) > 1 else 0.0,
        "avg_mrr_mean": round(mean(mrrs), 4) if mrrs else None,
        "avg_mrr_std": round(pstdev(mrrs), 4) if len(mrrs) > 1 else 0.0,
        "avg_ndcg_mean": round(mean(ndcgs), 4) if ndcgs else None,
        "avg_ndcg_std": round(pstdev(ndcgs), 4) if len(ndcgs) > 1 else 0.0,
        "hit_rate_mean": round(mean(hit_rates), 4) if hit_rates else None,
        "hit_rate_std": round(pstdev(hit_rates), 4) if len(hit_rates) > 1 else 0.0,
    }


def _rank_key(item: dict[str, Any]) -> tuple[float, float, float]:
    return (
        float(item.get("avg_recall_mean") or 0.0),
        float(item.get("avg_mrr_mean") or 0.0),
        float(item.get("avg_ndcg_mean") or 0.0),
    )


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = list(rows[0].keys())
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def run(args: argparse.Namespace) -> int:
    output_dir = Path(args.output_dir)
    chunks_dir = output_dir / "chunks"
    retrieval_dir = output_dir / "retrieval"
    output_dir.mkdir(parents=True, exist_ok=True)
    chunks_dir.mkdir(parents=True, exist_ok=True)
    retrieval_dir.mkdir(parents=True, exist_ok=True)

    run_rows: list[dict[str, Any]] = []

    for strategy in STRATEGIES:
        for profile_name, profile in PROFILES.items():
            for seed in args.seeds:
                collection_name = (
                    f"{args.collection_prefix}_{strategy}_{profile_name}_s{seed}".lower()
                )
                chunk_output = chunks_dir / f"{collection_name}.json"
                retrieval_output = retrieval_dir / f"retrieval_eval_{collection_name}.json"

                build_cmd = [
                    sys.executable,
                    "scripts/build_chunk_strategy_collections.py",
                    "--source-kb-id",
                    args.source_kb_id,
                    "--strategy",
                    strategy,
                    "--chunk-size",
                    str(profile["chunk_size"]),
                    "--chunk-overlap",
                    str(profile["chunk_overlap"]),
                    "--seed",
                    str(seed),
                    "--collection",
                    collection_name,
                    "--chunk-output",
                    str(chunk_output),
                    "--persist-dir",
                    args.persist_dir,
                    "--overwrite",
                ]
                if args.doc_limit > 0:
                    build_cmd.extend(["--doc-limit", str(args.doc_limit)])
                _run_cmd(build_cmd)

                eval_cmd = [
                    sys.executable,
                    "scripts/run_retrieval_eval_v2.py",
                    "--dataset",
                    args.dataset,
                    "--chunks",
                    str(chunk_output),
                    "--collection",
                    collection_name,
                    "--persist-dir",
                    args.persist_dir,
                    "--retrieval-mode",
                    args.retrieval_mode,
                    "--top-k",
                    str(args.top_k),
                    "--vector-threshold",
                    str(args.vector_threshold),
                    "--keyword-threshold",
                    str(args.keyword_threshold),
                    "--vector-weight",
                    str(args.vector_weight),
                    "--match-protocol",
                    "evidence_text",
                    "--evidence-lexical-threshold",
                    str(args.evidence_lexical_threshold),
                    "--evidence-semantic-threshold",
                    str(args.evidence_semantic_threshold),
                    "--evidence-semantic-model",
                    args.evidence_semantic_model,
                    "--output",
                    str(retrieval_output),
                ]
                if args.eval_child_only:
                    eval_cmd.append("--eval-child-only")
                else:
                    eval_cmd.append("--eval-mixed-chunks")
                if args.limit > 0:
                    eval_cmd.extend(["--limit", str(args.limit)])
                _run_cmd(eval_cmd)

                report = _load_json(retrieval_output)
                summary = report.get("summary") or {}
                run_rows.append(
                    {
                        "strategy": strategy,
                        "profile": profile_name,
                        "seed": seed,
                        "collection": collection_name,
                        "chunk_size": profile["chunk_size"],
                        "chunk_overlap": profile["chunk_overlap"],
                        "hit_rate": summary.get("hit_rate"),
                        "avg_recall": summary.get("avg_recall"),
                        "avg_precision": summary.get("avg_precision"),
                        "avg_mrr": summary.get("avg_mrr"),
                        "avg_ndcg": summary.get("avg_ndcg"),
                        "report": str(retrieval_output),
                    }
                )

    _write_csv(output_dir / "runs.csv", run_rows)

    grouped: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for row in run_rows:
        grouped[(row["strategy"], row["profile"])].append(row)

    aggregate_rows: list[dict[str, Any]] = []
    for (strategy, profile), rows in grouped.items():
        stats = _aggregate_stats(rows)
        aggregate_rows.append(
            {
                "strategy": strategy,
                "profile": profile,
                "chunk_size": rows[0]["chunk_size"],
                "chunk_overlap": rows[0]["chunk_overlap"],
                **stats,
            }
        )

    aggregate_rows.sort(key=_rank_key, reverse=True)
    _write_csv(output_dir / "aggregate.csv", aggregate_rows)

    best = aggregate_rows[0] if aggregate_rows else None
    second = aggregate_rows[1] if len(aggregate_rows) > 1 else None

    margin_recall = None
    if best and second:
        margin_recall = float(best.get("avg_recall_mean") or 0.0) - float(
            second.get("avg_recall_mean") or 0.0
        )

    seed_top_strategy: dict[int, str] = {}
    for seed in args.seeds:
        seed_rows = [r for r in run_rows if int(r["seed"]) == int(seed)]
        if not seed_rows:
            continue
        best_seed = sorted(
            seed_rows,
            key=lambda r: (
                float(r.get("avg_recall") or 0.0),
                float(r.get("avg_mrr") or 0.0),
                float(r.get("avg_ndcg") or 0.0),
            ),
            reverse=True,
        )[0]
        seed_top_strategy[int(seed)] = str(best_seed["strategy"])

    unstable_seed_ranking = len(set(seed_top_strategy.values())) > 1 if seed_top_strategy else False
    need_expand = bool(
        (margin_recall is not None and margin_recall < args.expand_margin_threshold)
        or unstable_seed_ranking
    )

    summary = {
        "dataset": args.dataset,
        "source_kb_id": args.source_kb_id,
        "strategies": STRATEGIES,
        "profiles": PROFILES,
        "seeds": args.seeds,
        "run_count": len(run_rows),
        "best": best,
        "second": second,
        "recall_margin_best_vs_second": round(margin_recall, 6)
        if margin_recall is not None
        else None,
        "seed_top_strategy": seed_top_strategy,
        "unstable_seed_ranking": unstable_seed_ranking,
        "expand_triggered": need_expand,
        "expand_rule": {
            "recall_margin_threshold": args.expand_margin_threshold,
            "unstable_seed_ranking": True,
            "target_size_if_expand": "180-250",
        },
    }

    final_report = {
        "summary": summary,
        "aggregate": aggregate_rows,
        "runs": run_rows,
    }
    report_path = output_dir / "ablation_report.json"
    report_path.write_text(json.dumps(final_report, ensure_ascii=False, indent=2), encoding="utf-8")

    print("\n=== Chunking Ablation Summary ===")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print(f"Report written to: {report_path}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run blind/structure chunking ablation")
    parser.add_argument("--source-kb-id", required=True)
    parser.add_argument("--dataset", default="eval_dataset_ca942_5docs_advanced.json")
    parser.add_argument("--persist-dir", default="chroma_db")
    parser.add_argument("--collection-prefix", default="ablation")
    parser.add_argument("--output-dir", default="logs/chunking_ablation")

    parser.add_argument("--retrieval-mode", default="hybrid", choices=["vector", "keyword", "hybrid"])
    parser.add_argument("--top-k", type=int, default=10)
    parser.add_argument("--vector-threshold", type=float, default=0.2)
    parser.add_argument("--keyword-threshold", type=float, default=0.5)
    parser.add_argument("--vector-weight", type=float, default=0.5)
    parser.add_argument("--eval-child-only", dest="eval_child_only", action="store_true")
    parser.add_argument("--eval-mixed-chunks", dest="eval_child_only", action="store_false")

    parser.add_argument("--evidence-lexical-threshold", type=float, default=0.7)
    parser.add_argument("--evidence-semantic-threshold", type=float, default=0.82)
    parser.add_argument("--evidence-semantic-model", default="BAAI/bge-m3")

    parser.add_argument("--seeds", nargs="+", type=int, default=[11, 22, 33])
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--doc-limit", type=int, default=0)
    parser.add_argument("--expand-margin-threshold", type=float, default=0.03)
    parser.set_defaults(eval_child_only=True)
    return parser


if __name__ == "__main__":
    raise SystemExit(run(build_parser().parse_args()))
