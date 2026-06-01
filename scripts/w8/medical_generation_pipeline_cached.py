#!/usr/bin/env python3
"""
Medical generation pipeline with cache support:
1. Load retrieval results
2. Apply soft time filtering
3. Assemble context
4. Render staged prompts
5. Use local LLM generation via Ollama
6. Cache low-temperature successful stage outputs
7. Produce final answer with intermediate results and metrics

Usage example:
python3 scripts/w8/medical_generation_pipeline_cached.py \
  --query "What is the effect of metformin on cardiovascular disease after 2020?" \
  --retrieval-json "data/pmc/output_retrieval_pipeline/retrieval_pipeline_output.json" \
  --model-name "qwen3:8b" \
  --base-url "http://localhost:11434" \
  --output-dir "data/pmc/output_medical_generation_cached"
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Dict, Any, List, Optional

PROJECT_ROOT = Path(__file__).resolve().parents[2]

import sys
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.w6.context_assembler import ContextAssembler, load_retrieval_results
from scripts.w6.prompt_templates import render_prompt
from scripts.w7.llm_generator import LLMGenerator
from scripts.w8.generation_cache import GenerationCache


DISCLAIMER_TEXT = (
    "Disclaimer: This answer is generated from retrieved medical literature chunks and a local language model. "
    "It is for research and prototyping purposes only and should not be treated as medical advice."
)


def extract_year_from_pub_date(pub_date: Optional[str]) -> Optional[int]:
    if not pub_date:
        return None
    pub_date = str(pub_date).strip()
    if len(pub_date) >= 4 and pub_date[:4].isdigit():
        return int(pub_date[:4])
    return None


def matches_time_filter(doc: Dict[str, Any], filters: Dict[str, Any]) -> bool:
    if not filters:
        return True

    year = extract_year_from_pub_date(doc.get("pub_date"))
    if year is None:
        return False

    year_gte = filters.get("year_gte")
    year_lte = filters.get("year_lte")

    if year_gte is not None and year < year_gte:
        return False
    if year_lte is not None and year > year_lte:
        return False

    return True


def apply_soft_time_filter(
    reranked_results: List[Dict[str, Any]],
    query_filters: Dict[str, Any],
    min_keep: int = 4,
    max_backfill: int = 2,
) -> List[Dict[str, Any]]:
    if not query_filters:
        output = []
        for doc in reranked_results:
            enriched = dict(doc)
            enriched["matches_time_filter"] = True
            enriched["time_filter_status"] = "no_filter"
            output.append(enriched)
        return output

    matched = []
    unmatched = []

    for doc in reranked_results:
        enriched = dict(doc)
        ok = matches_time_filter(enriched, query_filters)
        enriched["matches_time_filter"] = ok

        if ok:
            enriched["time_filter_status"] = "strict_match"
            matched.append(enriched)
        else:
            enriched["time_filter_status"] = "excluded_by_time"
            unmatched.append(enriched)

    if len(matched) >= min_keep:
        return matched

    backfill_needed = min(min_keep - len(matched), max_backfill)
    backfill_docs = unmatched[:backfill_needed]

    backfilled = []
    for doc in backfill_docs:
        enriched = dict(doc)
        enriched["time_filter_status"] = "backfill"
        backfilled.append(enriched)

    return matched + backfilled


class MedicalGenerationPipelineCached:
    def __init__(
        self,
        model_name: str = "qwen3:8b",
        base_url: str = "http://localhost:11434",
        tokenizer_name: str = "BAAI/bge-base-en-v1.5",
        max_context_tokens: int = 1800,
        max_chunks: int = 8,
        timeout: int = 180,
        cache_dir: str = "data/pmc/generation_cache",
        cache_ttl_seconds: int = 7 * 24 * 3600,
        cache_max_entries: int = 500,
        cache_temperature_threshold: float = 0.3,
    ):
        self.context_assembler = ContextAssembler(
            tokenizer_name=tokenizer_name,
            max_context_tokens=max_context_tokens,
            max_chunks=max_chunks,
        )
        self.generator = LLMGenerator(
            model_name=model_name,
            base_url=base_url,
            timeout=timeout,
            default_temperature=0.2,
            default_max_tokens=900,
        )
        self.cache = GenerationCache(
            cache_dir=cache_dir,
            ttl_seconds=cache_ttl_seconds,
            max_entries=cache_max_entries,
            cache_temperature_threshold=cache_temperature_threshold,
        )

    def _extract_selected_source_info(self, selected_chunks: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        sources = []
        seen = set()

        for chunk in selected_chunks:
            meta = chunk.get("metadata", {})
            key = (
                meta.get("doc_id"),
                meta.get("source_title"),
                meta.get("journal"),
                meta.get("pub_date"),
            )
            if key in seen:
                continue
            seen.add(key)

            sources.append({
                "doc_id": meta.get("doc_id"),
                "source_title": meta.get("source_title"),
                "journal": meta.get("journal"),
                "pub_date": meta.get("pub_date"),
                "chunk_id": chunk.get("chunk_id"),
            })

        return sources

    def _format_sources(self, selected_chunks: List[Dict[str, Any]]) -> List[str]:
        lines = []
        source_info = self._extract_selected_source_info(selected_chunks)

        for i, item in enumerate(source_info, start=1):
            lines.append(
                f"[{i}] {item.get('source_title')} | {item.get('journal')} | "
                f"{item.get('pub_date')} | chunk={item.get('chunk_id')}"
            )
        return lines

    def _append_references(self, answer: str, selected_chunks: List[Dict[str, Any]]) -> str:
        refs = self._format_sources(selected_chunks)
        if not refs:
            return answer.strip()
        return answer.strip() + "\n\nSources:\n" + "\n".join(refs)

    def _postprocess_answer(self, answer: str, selected_chunks: List[Dict[str, Any]]) -> str:
        answer = answer.strip()
        answer = self._append_references(answer, selected_chunks)
        answer = answer + "\n\n" + DISCLAIMER_TEXT
        return answer

    def run_stage(
        self,
        stage_name: str,
        variables: Dict[str, Any],
        require_json: bool = True,
    ) -> Dict[str, Any]:
        rendered = render_prompt(stage_name=stage_name, variables=variables)

        temperature = rendered["temperature"]
        max_tokens = rendered["max_tokens"]
        system_prompt = rendered["system_prompt"]
        user_prompt = rendered["user_prompt"]

        cache_key = self.cache.build_cache_key(
            query=variables.get("query", ""),
            context=variables.get("context", ""),
            stage_name=stage_name,
            model_name=self.generator.model_name,
            temperature=temperature,
            max_tokens=max_tokens,
        )

        cached_payload = self.cache.get(cache_key)
        if cached_payload is not None:
            return {
                "stage_name": stage_name,
                "rendered_prompt": rendered,
                "generation_result": cached_payload["generation_result"],
                "cache": {
                    "hit": True,
                    "cache_key": cache_key,
                    "saved": False,
                },
            }

        result = self.generator.generate(
            user_prompt=user_prompt,
            system_prompt=system_prompt,
            temperature=temperature,
            max_tokens=max_tokens,
            require_json=require_json,
        )

        generation_result = {
            "success": result.success,
            "raw_text": result.raw_text,
            "parsed_json": result.parsed_json,
            "latency_seconds": result.latency_seconds,
            "model_name": result.model_name,
            "error": result.error,
            "debug_info": result.debug_info,
        }

        # 关键修正：只缓存成功且有内容的结果
        cache_saved = False
        if generation_result["success"] and generation_result["raw_text"].strip():
            cache_saved = self.cache.set(
                cache_key=cache_key,
                data={"generation_result": generation_result},
                temperature=temperature,
            )

        return {
            "stage_name": stage_name,
            "rendered_prompt": rendered,
            "generation_result": generation_result,
            "cache": {
                "hit": False,
                "cache_key": cache_key,
                "saved": cache_saved,
            },
        }

    def run(
        self,
        query: str,
        retrieval_json: Path,
        use_evidence_evaluator: bool = True,
        use_critical_reviewer: bool = True,
    ) -> Dict[str, Any]:
        pipeline_start = time.time()
        stage_times: Dict[str, float] = {}
        stage_success: Dict[str, bool] = {}
        token_counts: Dict[str, int] = {}
        cache_stats = {
            "hits": 0,
            "misses": 0,
        }

        t0 = time.time()
        query_info, reranked_results = load_retrieval_results(retrieval_json)

        query_filters = query_info.get("filters", {}) or {}
        filtered_results = apply_soft_time_filter(
            reranked_results=reranked_results,
            query_filters=query_filters,
            min_keep=4,
            max_backfill=2,
        )

        context_result = self.context_assembler.assemble_context(filtered_results)
        stage_times["context_assembly"] = time.time() - t0
        stage_success["context_assembly"] = True
        token_counts["context_tokens"] = context_result["metadata"]["estimated_tokens"]

        context_text = context_result["context_text"]
        selected_chunks = context_result["selected_chunks"]

        evidence_evaluation = None
        evidence_notes = ""

        if use_evidence_evaluator:
            t0 = time.time()
            eval_stage = self.run_stage(
                stage_name="evidence_evaluator",
                variables={
                    "query": query,
                    "context": context_text,
                },
                require_json=False,
            )
            stage_times["evidence_evaluator"] = time.time() - t0
            stage_success["evidence_evaluator"] = eval_stage["generation_result"]["success"]
            cache_stats["hits"] += int(eval_stage["cache"]["hit"])
            cache_stats["misses"] += int(not eval_stage["cache"]["hit"])

            evidence_evaluation = eval_stage
            evidence_notes = eval_stage["generation_result"]["raw_text"].strip()
            token_counts["evidence_evaluator_output_chars"] = len(evidence_notes)
        else:
            stage_success["evidence_evaluator"] = False
            stage_times["evidence_evaluator"] = 0.0

        t0 = time.time()
        draft_stage = self.run_stage(
            stage_name="answer_generator",
            variables={
                "query": query,
                "context": context_text,
                "evidence_notes": evidence_notes,
            },
            require_json=False,
        )
        stage_times["answer_generator"] = time.time() - t0
        stage_success["answer_generator"] = draft_stage["generation_result"]["success"]
        cache_stats["hits"] += int(draft_stage["cache"]["hit"])
        cache_stats["misses"] += int(not draft_stage["cache"]["hit"])

        draft_answer = draft_stage["generation_result"]["raw_text"].strip()
        token_counts["draft_answer_chars"] = len(draft_answer)

        review_feedback = None
        review_notes = ""

        if use_critical_reviewer:
            t0 = time.time()
            review_stage = self.run_stage(
                stage_name="critical_reviewer",
                variables={
                    "query": query,
                    "context": context_text,
                    "draft_answer": draft_answer,
                },
                require_json=False,
            )
            stage_times["critical_reviewer"] = time.time() - t0
            stage_success["critical_reviewer"] = review_stage["generation_result"]["success"]
            cache_stats["hits"] += int(review_stage["cache"]["hit"])
            cache_stats["misses"] += int(not review_stage["cache"]["hit"])

            review_feedback = review_stage
            review_notes = review_stage["generation_result"]["raw_text"].strip()
            token_counts["review_feedback_chars"] = len(review_notes)
        else:
            stage_success["critical_reviewer"] = False
            stage_times["critical_reviewer"] = 0.0

        t0 = time.time()
        final_stage = self.run_stage(
            stage_name="final_assembler",
            variables={
                "query": query,
                "context": context_text,
                "draft_answer": draft_answer,
                "review_notes": review_notes,
            },
            require_json=False,
        )
        stage_times["final_assembler"] = time.time() - t0
        stage_success["final_assembler"] = final_stage["generation_result"]["success"]
        cache_stats["hits"] += int(final_stage["cache"]["hit"])
        cache_stats["misses"] += int(not final_stage["cache"]["hit"])

        final_answer_raw = final_stage["generation_result"]["raw_text"].strip()

        if not final_answer_raw:
            final_answer_raw = draft_answer

        final_answer = self._postprocess_answer(final_answer_raw, selected_chunks)
        token_counts["final_answer_chars"] = len(final_answer)

        total_time_seconds = time.time() - pipeline_start

        result = {
            "query": query,
            "answer": final_answer,
            "context_metadata": context_result["metadata"],
            "time_filtering": {
                "query_filters": query_filters,
                "original_reranked_count": len(reranked_results),
                "post_time_filter_count": len(filtered_results),
                "strict_match_count": sum(1 for x in filtered_results if x.get("time_filter_status") == "strict_match"),
                "backfill_count": sum(1 for x in filtered_results if x.get("time_filter_status") == "backfill"),
            },
            "generation_metrics": {
                "total_time_seconds": total_time_seconds,
                "stage_times": stage_times,
                "token_counts": token_counts,
                "stage_success": stage_success,
                "cache_stats": cache_stats,
            },
            "intermediate_results": {
                "evidence_evaluation": evidence_evaluation,
                "draft_answer": draft_stage,
                "review_feedback": review_feedback,
                "final_stage": final_stage,
            },
            "sources": self._format_sources(selected_chunks),
            "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        }

        return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--query", required=True)
    parser.add_argument("--retrieval-json", required=True)
    parser.add_argument("--model-name", default="qwen3:8b")
    parser.add_argument("--base-url", default="http://localhost:11434")
    parser.add_argument("--tokenizer-name", default="BAAI/bge-base-en-v1.5")
    parser.add_argument("--max-context-tokens", type=int, default=1800)
    parser.add_argument("--max-chunks", type=int, default=8)
    parser.add_argument("--timeout", type=int, default=180)
    parser.add_argument("--disable-evidence-evaluator", action="store_true")
    parser.add_argument("--disable-critical-reviewer", action="store_true")
    parser.add_argument("--cache-dir", default="data/pmc/generation_cache")
    parser.add_argument("--cache-ttl-seconds", type=int, default=7 * 24 * 3600)
    parser.add_argument("--cache-max-entries", type=int, default=500)
    parser.add_argument("--cache-temperature-threshold", type=float, default=0.3)
    parser.add_argument("--output-dir", required=True)
    args = parser.parse_args()

    pipeline = MedicalGenerationPipelineCached(
        model_name=args.model_name,
        base_url=args.base_url,
        tokenizer_name=args.tokenizer_name,
        max_context_tokens=args.max_context_tokens,
        max_chunks=args.max_chunks,
        timeout=args.timeout,
        cache_dir=args.cache_dir,
        cache_ttl_seconds=args.cache_ttl_seconds,
        cache_max_entries=args.cache_max_entries,
        cache_temperature_threshold=args.cache_temperature_threshold,
    )

    result = pipeline.run(
        query=args.query,
        retrieval_json=Path(args.retrieval_json),
        use_evidence_evaluator=not args.disable_evidence_evaluator,
        use_critical_reviewer=not args.disable_critical_reviewer,
    )

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    with open(output_dir / "medical_generation_output.json", "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)

    with open(output_dir / "final_answer.txt", "w", encoding="utf-8") as f:
        f.write(result["answer"])

    summary = {
        "query": result["query"],
        "timestamp": result["timestamp"],
        "total_time_seconds": result["generation_metrics"]["total_time_seconds"],
        "context_tokens": result["context_metadata"]["estimated_tokens"],
        "answer_chars": len(result["answer"]),
        "stage_success": result["generation_metrics"]["stage_success"],
        "cache_stats": result["generation_metrics"]["cache_stats"],
        "time_filtering": result["time_filtering"],
    }

    with open(output_dir / "medical_generation_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    print("Done.")
    print(f"Saved: {output_dir / 'medical_generation_output.json'}")
    print(f"Saved: {output_dir / 'final_answer.txt'}")
    print(f"Saved: {output_dir / 'medical_generation_summary.json'}")
    print("\nPreview summary:")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
