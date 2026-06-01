#!/usr/bin/env python3
"""
Batch test script for medical generation pipeline.

This script:
1. Defines a small test query set
2. Runs MedicalGenerationPipeline on each query
3. Saves per-query outputs
4. Logs summary metrics across all test runs

Usage:
python3 scripts/w7/test_generation_pipeline.py \
  --retrieval-json "data/pmc/output_retrieval_pipeline/retrieval_pipeline_output.json" \
  --model-name "qwen3:8b" \
  --base-url "http://localhost:11434" \
  --output-dir "data/pmc/output_generation_tests"
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import List, Dict, Any

PROJECT_ROOT = Path(__file__).resolve().parents[2]

import sys
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.w7.medical_generation_pipeline import MedicalGenerationPipeline


TEST_QUERIES = [
    "What is the effect of metformin on cardiovascular disease after 2020?",
    "Does aspirin reduce risk after MI?",
    "Recent studies on warfarin and stroke prevention",
]


def safe_filename(text: str) -> str:
    import re
    text = text.lower().strip()
    text = re.sub(r"[^a-z0-9]+", "_", text)
    return text.strip("_")[:80]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--retrieval-json", required=True)
    parser.add_argument("--model-name", default="qwen3:8b")
    parser.add_argument("--base-url", default="http://localhost:11434")
    parser.add_argument("--output-dir", required=True)
    args = parser.parse_args()

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    pipeline = MedicalGenerationPipeline(
        model_name=args.model_name,
        base_url=args.base_url,
    )

    summary_rows: List[Dict[str, Any]] = []
    all_results: List[Dict[str, Any]] = []

    for idx, query in enumerate(TEST_QUERIES, start=1):
        print(f"\nRunning test {idx}/{len(TEST_QUERIES)}")
        print(f"Query: {query}")

        result = pipeline.run(
            query=query,
            retrieval_json=Path(args.retrieval_json),
            use_evidence_evaluator=True,
            use_critical_reviewer=True,
        )

        query_slug = safe_filename(query)
        query_dir = output_dir / f"{idx:02d}_{query_slug}"
        query_dir.mkdir(parents=True, exist_ok=True)

        with open(query_dir / "result.json", "w", encoding="utf-8") as f:
            json.dump(result, f, ensure_ascii=False, indent=2)

        with open(query_dir / "final_answer.txt", "w", encoding="utf-8") as f:
            f.write(result["answer"])

        with open(query_dir / "sources.txt", "w", encoding="utf-8") as f:
            f.write("\n".join(result["sources"]))

        metrics = result["generation_metrics"]
        row = {
            "query": query,
            "timestamp": result["timestamp"],
            "total_time_seconds": metrics["total_time_seconds"],
            "context_tokens": result["context_metadata"]["estimated_tokens"],
            "answer_chars": len(result["answer"]),
            "context_assembly_success": metrics["stage_success"].get("context_assembly"),
            "evidence_evaluator_success": metrics["stage_success"].get("evidence_evaluator"),
            "answer_generator_success": metrics["stage_success"].get("answer_generator"),
            "critical_reviewer_success": metrics["stage_success"].get("critical_reviewer"),
            "final_assembler_success": metrics["stage_success"].get("final_assembler"),
            "source_count": len(result["sources"]),
        }
        summary_rows.append(row)
        all_results.append(result)

    # save summary logs
    import pandas as pd

    summary_df = pd.DataFrame(summary_rows)
    summary_df.to_csv(output_dir / "generation_test_summary.csv", index=False)

    with open(output_dir / "generation_test_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary_rows, f, ensure_ascii=False, indent=2)

    aggregate = {
        "total_queries_tested": len(summary_rows),
        "avg_total_time_seconds": float(summary_df["total_time_seconds"].mean()) if len(summary_df) else 0.0,
        "avg_answer_chars": float(summary_df["answer_chars"].mean()) if len(summary_df) else 0.0,
        "avg_context_tokens": float(summary_df["context_tokens"].mean()) if len(summary_df) else 0.0,
    }

    with open(output_dir / "generation_test_aggregate.json", "w", encoding="utf-8") as f:
        json.dump(aggregate, f, ensure_ascii=False, indent=2)

    print("\nDone.")
    print(f"Saved: {output_dir / 'generation_test_summary.csv'}")
    print(f"Saved: {output_dir / 'generation_test_summary.json'}")
    print(f"Saved: {output_dir / 'generation_test_aggregate.json'}")
    print("\nAggregate:")
    print(json.dumps(aggregate, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()