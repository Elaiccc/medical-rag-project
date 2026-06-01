#!/usr/bin/env python3
"""
Batch test script for:
1. cached medical generation pipeline
2. answer evaluation
3. optional parallel execution

This script:
- runs a small set of medical test queries
- uses cached generation pipeline
- evaluates generated answers against reference answers
- saves per-query outputs
- saves summary and aggregate metrics

Usage:
python3 scripts/w8/test_generation_with_eval.py \
  --retrieval-json "data/pmc/output_retrieval_pipeline/retrieval_pipeline_output.json" \
  --model-name "qwen3:8b" \
  --base-url "http://localhost:11434" \
  --reference-dir "data/pmc/reference_answers" \
  --output-dir "data/pmc/output_generation_eval_tests"
"""

from __future__ import annotations

import argparse
import json
import os
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import List, Dict, Any, Tuple

PROJECT_ROOT = Path(__file__).resolve().parents[2]

import sys
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.w8.medical_generation_pipeline_cached import MedicalGenerationPipelineCached
from scripts.w8.answer_evaluator import evaluate_answer


TEST_QUERIES = [
    {
        "query": "What is the effect of metformin on cardiovascular disease after 2020?",
        "reference_file": "metformin_reference.txt",
    },
    {
        "query": "Does aspirin reduce risk after MI?",
        "reference_file": "aspirin_mi_reference.txt",
    },
    {
        "query": "Recent studies on warfarin and stroke prevention",
        "reference_file": "warfarin_stroke_reference.txt",
    },
]


def safe_filename(text: str) -> str:
    import re
    text = text.lower().strip()
    text = re.sub(r"[^a-z0-9]+", "_", text)
    return text.strip("_")[:80]


def strip_sources_and_disclaimer(answer: str) -> str:
    """
    Keep only the main answer body for evaluation.
    Removes appended Sources section and Disclaimer section.
    """
    if not answer:
        return ""

    text = answer

    # cut Sources section if present
    if "\n\nSources:\n" in text:
        text = text.split("\n\nSources:\n", 1)[0]

    # cut Disclaimer if present
    if "\n\nDisclaimer:" in text:
        text = text.split("\n\nDisclaimer:", 1)[0]

    return text.strip()


def load_reference(reference_dir: Path, filename: str) -> str:
    path = reference_dir / filename
    if not path.exists():
        raise FileNotFoundError(f"Reference answer file not found: {path}")
    return path.read_text(encoding="utf-8").strip()


def run_single_query(
    item: Dict[str, str],
    retrieval_json: Path,
    model_name: str,
    base_url: str,
    reference_dir: Path,
    output_dir: Path,
) -> Dict[str, Any]:
    query = item["query"]
    reference_file = item["reference_file"]
    query_slug = safe_filename(query)

    pipeline = MedicalGenerationPipelineCached(
        model_name=model_name,
        base_url=base_url,
    )

    result = pipeline.run(
        query=query,
        retrieval_json=retrieval_json,
        use_evidence_evaluator=True,
        use_critical_reviewer=True,
    )

    reference_answer = load_reference(reference_dir, reference_file)
    main_answer = strip_sources_and_disclaimer(result["answer"])

    evaluation = evaluate_answer(
        generated=main_answer,
        reference=reference_answer,
    )

    query_dir = output_dir / query_slug
    query_dir.mkdir(parents=True, exist_ok=True)

    with open(query_dir / "result.json", "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)

    with open(query_dir / "final_answer.txt", "w", encoding="utf-8") as f:
        f.write(result["answer"])

    with open(query_dir / "main_answer_only.txt", "w", encoding="utf-8") as f:
        f.write(main_answer)

    with open(query_dir / "reference_answer.txt", "w", encoding="utf-8") as f:
        f.write(reference_answer)

    with open(query_dir / "evaluation.json", "w", encoding="utf-8") as f:
        json.dump(evaluation, f, ensure_ascii=False, indent=2)

    with open(query_dir / "sources.txt", "w", encoding="utf-8") as f:
        f.write("\n".join(result["sources"]))

    rouge = evaluation["rouge"]
    key_info = evaluation["key_info"]
    hallucination = evaluation["hallucination"]
    readability = evaluation["readability"]
    metrics = result["generation_metrics"]

    summary_row = {
        "query": query,
        "timestamp": result["timestamp"],
        "total_time_seconds": metrics["total_time_seconds"],
        "context_tokens": result["context_metadata"]["estimated_tokens"],
        "answer_chars": len(result["answer"]),
        "main_answer_chars": len(main_answer),
        "cache_hits": metrics["cache_stats"]["hits"],
        "cache_misses": metrics["cache_stats"]["misses"],
        "context_assembly_success": metrics["stage_success"].get("context_assembly"),
        "evidence_evaluator_success": metrics["stage_success"].get("evidence_evaluator"),
        "answer_generator_success": metrics["stage_success"].get("answer_generator"),
        "critical_reviewer_success": metrics["stage_success"].get("critical_reviewer"),
        "final_assembler_success": metrics["stage_success"].get("final_assembler"),
        "source_count": len(result["sources"]),
        "rouge1_fmeasure": rouge["rouge1_fmeasure"],
        "rouge2_fmeasure": rouge["rouge2_fmeasure"],
        "rougeL_fmeasure": rouge["rougeL_fmeasure"],
        "overall_key_info_recall": key_info["overall_key_info_recall"],
        "hallucination_risk_score": hallucination["hallucination_risk_score"],
        "hallucination_total_hits": hallucination["total_risk_hits"],
        "avg_sentence_length_words": readability["avg_sentence_length_words"],
        "strict_match_count": result["time_filtering"]["strict_match_count"],
        "backfill_count": result["time_filtering"]["backfill_count"],
    }

    return {
        "query": query,
        "result": result,
        "evaluation": evaluation,
        "summary_row": summary_row,
    }


def compute_aggregate(summary_rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    if not summary_rows:
        return {
            "total_queries_tested": 0,
            "avg_total_time_seconds": 0.0,
            "avg_answer_chars": 0.0,
            "avg_context_tokens": 0.0,
            "avg_rouge1_fmeasure": 0.0,
            "avg_rouge2_fmeasure": 0.0,
            "avg_rougeL_fmeasure": 0.0,
            "avg_key_info_recall": 0.0,
            "avg_hallucination_risk_score": 0.0,
            "avg_sentence_length_words": 0.0,
            "total_cache_hits": 0,
            "total_cache_misses": 0,
        }

    def avg(key: str) -> float:
        values = [row[key] for row in summary_rows if row[key] is not None]
        return float(sum(values) / len(values)) if values else 0.0

    return {
        "total_queries_tested": len(summary_rows),
        "avg_total_time_seconds": avg("total_time_seconds"),
        "avg_answer_chars": avg("answer_chars"),
        "avg_context_tokens": avg("context_tokens"),
        "avg_rouge1_fmeasure": avg("rouge1_fmeasure"),
        "avg_rouge2_fmeasure": avg("rouge2_fmeasure"),
        "avg_rougeL_fmeasure": avg("rougeL_fmeasure"),
        "avg_key_info_recall": avg("overall_key_info_recall"),
        "avg_hallucination_risk_score": avg("hallucination_risk_score"),
        "avg_sentence_length_words": avg("avg_sentence_length_words"),
        "total_cache_hits": int(sum(row["cache_hits"] for row in summary_rows)),
        "total_cache_misses": int(sum(row["cache_misses"] for row in summary_rows)),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--retrieval-json", required=True)
    parser.add_argument("--model-name", default="qwen3:8b")
    parser.add_argument("--base-url", default="http://localhost:11434")
    parser.add_argument("--reference-dir", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--parallel", action="store_true")
    parser.add_argument("--max-workers", type=int, default=min(4, (os.cpu_count() or 2)))
    args = parser.parse_args()

    retrieval_json = Path(args.retrieval_json)
    reference_dir = Path(args.reference_dir)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    all_outputs: List[Dict[str, Any]] = []

    if args.parallel:
        with ThreadPoolExecutor(max_workers=args.max_workers) as executor:
            futures = [
                executor.submit(
                    run_single_query,
                    item,
                    retrieval_json,
                    args.model_name,
                    args.base_url,
                    reference_dir,
                    output_dir,
                )
                for item in TEST_QUERIES
            ]
            for future in as_completed(futures):
                all_outputs.append(future.result())
    else:
        for item in TEST_QUERIES:
            output = run_single_query(
                item=item,
                retrieval_json=retrieval_json,
                model_name=args.model_name,
                base_url=args.base_url,
                reference_dir=reference_dir,
                output_dir=output_dir,
            )
            all_outputs.append(output)

    # keep deterministic order matching TEST_QUERIES
    query_to_rank = {item["query"]: i for i, item in enumerate(TEST_QUERIES)}
    all_outputs = sorted(all_outputs, key=lambda x: query_to_rank[x["query"]])

    summary_rows = [x["summary_row"] for x in all_outputs]
    aggregate = compute_aggregate(summary_rows)

    import pandas as pd

    summary_df = pd.DataFrame(summary_rows)
    summary_df.to_csv(output_dir / "generation_eval_summary.csv", index=False)

    with open(output_dir / "generation_eval_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary_rows, f, ensure_ascii=False, indent=2)

    with open(output_dir / "generation_eval_aggregate.json", "w", encoding="utf-8") as f:
        json.dump(aggregate, f, ensure_ascii=False, indent=2)

    print("Done.")
    print(f"Saved: {output_dir / 'generation_eval_summary.csv'}")
    print(f"Saved: {output_dir / 'generation_eval_summary.json'}")
    print(f"Saved: {output_dir / 'generation_eval_aggregate.json'}")
    print("\nAggregate:")
    print(json.dumps(aggregate, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()