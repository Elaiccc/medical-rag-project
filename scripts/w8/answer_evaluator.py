#!/usr/bin/env python3
"""
Answer evaluator for medical generation results.

This module evaluates generated answers from multiple perspectives:
1. ROUGE-based text similarity
2. Key medical information coverage recall
3. Hallucination-risk signal detection
4. Readability statistics

Improvements in this version:
- Automatically strips Sources and Disclaimer sections
- Uses richer medical key information patterns
- Keeps output structure compatible with earlier scripts

Usage example:
python3 scripts/w8/answer_evaluator.py \
  --generated-file "data/pmc/output_medical_generation/final_answer.txt" \
  --reference-file "data/pmc/reference_answers/metformin_reference.txt"
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Dict, Any, List

from rouge_score import rouge_scorer


# -------------------------------------------------
# Medical key information patterns
# -------------------------------------------------
KEY_PATTERNS = {
    "percentage": r"\b\d+(?:\.\d+)?\s*%",
    "dose": r"\b\d+(?:\.\d+)?\s*(?:mg|g|mcg|μg|ug|ml|mL)\b",
    "time_range": r"\b\d+\s*(?:day|days|week|weeks|month|months|year|years)\b",
    "safety": r"\b(?:risk|risks|side effect|side effects|adverse event|adverse events|adverse reaction|bleeding|harm|toxicity|safe|safety)\b",
    "treatment": r"\b(?:recommend|recommended|recommendation|treatment|therapy|therapeutic|regimen|management|guideline|first-line|second-line)\b",
    "mechanism": r"\b(?:mechanism|pathway|pathways|mode of action|acts by|works by|作用|机制|原理)\b",
    "cardiovascular_terms": r"\b(?:cardiovascular|cardiac|heart attack|myocardial infarction|mi|stroke|ischemic stroke|vascular)\b",
    "outcome_terms": r"\b(?:mortality|all-cause mortality|cardiovascular death|event|events|outcome|outcomes|benefit|reduction|improvement)\b",
    "evidence_type": r"\b(?:meta-analysis|systematic review|randomized trial|randomized trials|cohort study|cohort studies|observational study|observational studies)\b",
    "evidence_strength": r"\b(?:statistically significant|not statistically significant|significant|uncertain|uncertainty|limited evidence|inconclusive|more studies are needed)\b",
}


# -------------------------------------------------
# Hallucination / overclaiming risk patterns
# -------------------------------------------------
HALLUCINATION_PATTERNS = {
    "research_shows_absolute": r"\b(?:research shows|studies show|research has shown)\b",
    "proven": r"\b(?:proven|has been proven|已被证明)\b",
    "hundred_percent": r"\b100\s*%\b",
    "completely_safe_or_effective": r"\bcompletely\s+(?:safe|effective|harmless)\b",
    "always_never": r"\b(?:always|never)\b",
    "guaranteed": r"\b(?:guaranteed|guarantees)\b",
}


def load_text(path: Path) -> str:
    return path.read_text(encoding="utf-8").strip()


def strip_sources_and_disclaimer(text: str) -> str:
    """
    Remove appended Sources and Disclaimer sections so evaluation
    focuses on the answer body itself.
    """
    if not text:
        return ""

    cleaned = text

    if "\n\nSources:\n" in cleaned:
        cleaned = cleaned.split("\n\nSources:\n", 1)[0]

    if "\n\nDisclaimer:" in cleaned:
        cleaned = cleaned.split("\n\nDisclaimer:", 1)[0]

    return cleaned.strip()


def normalize_text(text: str) -> str:
    text = strip_sources_and_disclaimer(text)
    text = text.strip()
    text = re.sub(r"\s+", " ", text)
    return text


def compute_rouge_scores(generated: str, reference: str) -> Dict[str, float]:
    scorer = rouge_scorer.RougeScorer(["rouge1", "rouge2", "rougeL"], use_stemmer=True)
    scores = scorer.score(reference, generated)
    return {
        "rouge1_fmeasure": scores["rouge1"].fmeasure,
        "rouge2_fmeasure": scores["rouge2"].fmeasure,
        "rougeL_fmeasure": scores["rougeL"].fmeasure,
    }


def extract_pattern_matches(text: str, patterns: Dict[str, str]) -> Dict[str, List[str]]:
    text = text or ""
    results: Dict[str, List[str]] = {}

    for key, pattern in patterns.items():
        matches = [m.group(0) for m in re.finditer(pattern, text, flags=re.IGNORECASE)]
        cleaned = [normalize_text(str(x)) for x in matches if normalize_text(str(x))]
        results[key] = sorted(set(cleaned))

    return results


def compute_key_info_recall(
    generated: str,
    reference: str,
) -> Dict[str, Any]:
    gen_matches = extract_pattern_matches(generated, KEY_PATTERNS)
    ref_matches = extract_pattern_matches(reference, KEY_PATTERNS)

    per_field = {}
    total_overlap = 0
    total_ref = 0

    for field in KEY_PATTERNS.keys():
        gen_set = set(gen_matches.get(field, []))
        ref_set = set(ref_matches.get(field, []))

        overlap = len(gen_set & ref_set)
        ref_count = len(ref_set)
        recall = overlap / ref_count if ref_count > 0 else None

        per_field[field] = {
            "generated_matches": sorted(gen_set),
            "reference_matches": sorted(ref_set),
            "overlap_count": overlap,
            "reference_count": ref_count,
            "recall": recall,
        }

        total_overlap += overlap
        total_ref += ref_count

    overall_recall = total_overlap / total_ref if total_ref > 0 else None

    return {
        "overall_key_info_recall": overall_recall,
        "total_overlap": total_overlap,
        "total_reference_matches": total_ref,
        "per_field": per_field,
    }


def detect_hallucination_risk(text: str) -> Dict[str, Any]:
    findings = {}
    total_hits = 0

    for label, pattern in HALLUCINATION_PATTERNS.items():
        hits = [m.group(0) for m in re.finditer(pattern, text or "", flags=re.IGNORECASE)]
        findings[label] = hits
        total_hits += len(hits)

    # simple risk score: more risky phrases => lower score
    hallucination_risk_score = max(0.0, 1.0 - min(total_hits, 10) / 10.0)

    return {
        "hallucination_risk_score": hallucination_risk_score,
        "total_risk_hits": total_hits,
        "pattern_hits": findings,
    }


def split_sentences(text: str) -> List[str]:
    if not text.strip():
        return []
    parts = re.split(r"(?<=[.!?])\s+", text.strip())
    return [p.strip() for p in parts if p.strip()]


def compute_readability(text: str) -> Dict[str, Any]:
    sentences = split_sentences(text)
    words = re.findall(r"\b\w+\b", text)

    sentence_count = len(sentences)
    word_count = len(words)
    avg_sentence_length = word_count / sentence_count if sentence_count > 0 else 0.0

    return {
        "sentence_count": sentence_count,
        "word_count": word_count,
        "avg_sentence_length_words": avg_sentence_length,
    }


def evaluate_answer(generated: str, reference: str) -> Dict[str, Any]:
    generated = normalize_text(generated)
    reference = normalize_text(reference)

    rouge_metrics = compute_rouge_scores(generated, reference)
    key_info_metrics = compute_key_info_recall(generated, reference)
    hallucination_metrics = detect_hallucination_risk(generated)
    readability_metrics = compute_readability(generated)

    return {
        "rouge": rouge_metrics,
        "key_info": key_info_metrics,
        "hallucination": hallucination_metrics,
        "readability": readability_metrics,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--generated-file", required=True)
    parser.add_argument("--reference-file", required=True)
    args = parser.parse_args()

    generated = load_text(Path(args.generated_file))
    reference = load_text(Path(args.reference_file))

    result = evaluate_answer(generated, reference)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()