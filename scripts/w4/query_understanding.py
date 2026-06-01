#!/usr/bin/env python3
"""
Medical query understanding and enhancement module.

This module:
1. Cleans user medical queries
2. Detects simple medical entities with rules/patterns
3. Expands abbreviations and synonyms
4. Builds vector query (for BGE retrieval)
5. Builds keyword query (for lexical / hybrid retrieval)
6. Extracts simple time filters

Usage example:
python3 scripts/w4/query_understanding.py \
  --query "What is the effect of metformin on cardiovascular disease after 2020?"
"""

from __future__ import annotations

import argparse
import json
import re
from typing import Dict, List, Any


# -------------------------------------------------------------------
# Static medical synonym dictionary
# This is intentionally small for now, but structured for future expansion.
# -------------------------------------------------------------------
MEDICAL_SYNONYMS: Dict[str, List[str]] = {
    "mi": ["myocardial infarction", "heart attack"],
    "cvd": ["cardiovascular disease", "cardiovascular disorders"],
    "t2dm": ["type 2 diabetes", "type 2 diabetes mellitus"],
    "hf": ["heart failure"],
    "ms": ["multiple sclerosis"],
    "tb": ["tuberculosis"],
    "hiv": ["human immunodeficiency virus"],
    "htn": ["hypertension", "high blood pressure"],
    "dm": ["diabetes mellitus", "diabetes"],
    "statin": ["hmg-coa reductase inhibitor"],
    "heart attack": ["myocardial infarction", "mi"],
    "high blood pressure": ["hypertension", "htn"],
    "blood sugar": ["glucose", "blood glucose"],
    "cardiovascular disease": ["cvd", "cardiovascular disorders"],
    "type 2 diabetes": ["t2dm", "type 2 diabetes mellitus"],
}


# -------------------------------------------------------------------
# Medical entity patterns
# These are starter patterns only; can be expanded later.
# -------------------------------------------------------------------
MEDICAL_PATTERNS: Dict[str, str] = {
    "drug": r"\b(aspirin|metformin|atorvastatin|warfarin|insulin|statin|heparin)\b",
    "disease": r"\b(myocardial infarction|heart attack|cardiovascular disease|cvd|type 2 diabetes|t2dm|diabetes|diabetes mellitus|multiple sclerosis|ms|hypertension|high blood pressure|stroke|heart failure|hf|tuberculosis|tb|hiv|human immunodeficiency virus)\b",
    "outcome": r"\b(mortality|survival|risk|efficacy|safety|progression|adverse events?|outcome|outcomes|prevention|benefit|benefits|effect|effects)\b",
    "abbreviation": r"\b(mi|cvd|t2dm|hf|ms|tb|hiv|htn|dm)\b",
}


# -------------------------------------------------------------------
# Canonical mappings for abbreviations
# Used to enrich structured entities, not just expanded_terms.
# -------------------------------------------------------------------
ABBREVIATION_CANONICAL_MAP: Dict[str, Dict[str, str]] = {
    "mi": {"entity_type": "disease", "canonical": "myocardial infarction"},
    "cvd": {"entity_type": "disease", "canonical": "cardiovascular disease"},
    "t2dm": {"entity_type": "disease", "canonical": "type 2 diabetes"},
    "hf": {"entity_type": "disease", "canonical": "heart failure"},
    "ms": {"entity_type": "disease", "canonical": "multiple sclerosis"},
    "tb": {"entity_type": "disease", "canonical": "tuberculosis"},
    "hiv": {"entity_type": "disease", "canonical": "human immunodeficiency virus"},
    "htn": {"entity_type": "disease", "canonical": "hypertension"},
    "dm": {"entity_type": "disease", "canonical": "diabetes mellitus"},
}


# -------------------------------------------------------------------
# Query-side instruction for BGE
# -------------------------------------------------------------------
BGE_QUERY_PREFIX = "Represent this question for searching relevant passages: "


def clean_text(text: str) -> str:
    text = str(text).strip()
    text = re.sub(r"\s+", " ", text)
    return text


def normalize_for_matching(text: str) -> str:
    text = clean_text(text).lower()
    return text


def detect_entities(query: str) -> Dict[str, List[str]]:
    query_norm = normalize_for_matching(query)
    detected: Dict[str, List[str]] = {}

    for entity_type, pattern in MEDICAL_PATTERNS.items():
        matches = re.findall(pattern, query_norm, flags=re.IGNORECASE)
        cleaned_matches = []
        for m in matches:
            if isinstance(m, tuple):
                m = " ".join([x for x in m if x])
            m = clean_text(m).lower()
            if m:
                cleaned_matches.append(m)

        # deduplicate while preserving order
        seen = set()
        ordered = []
        for item in cleaned_matches:
            if item not in seen:
                seen.add(item)
                ordered.append(item)

        detected[entity_type] = ordered

    return detected


def enrich_entities_with_canonical_terms(detected_entities: Dict[str, List[str]]) -> Dict[str, List[str]]:
    """
    If an abbreviation maps to a canonical medical concept, add that canonical term
    into the appropriate entity bucket as well.
    """
    enriched = {k: list(v) for k, v in detected_entities.items()}

    for key in ["drug", "disease", "outcome", "abbreviation"]:
        if key not in enriched:
            enriched[key] = []

    for abbr in enriched.get("abbreviation", []):
        if abbr in ABBREVIATION_CANONICAL_MAP:
            target_type = ABBREVIATION_CANONICAL_MAP[abbr]["entity_type"]
            canonical = ABBREVIATION_CANONICAL_MAP[abbr]["canonical"].lower()
            if canonical not in enriched[target_type]:
                enriched[target_type].append(canonical)

    return enriched


def expand_terms(query: str, detected_entities: Dict[str, List[str]]) -> List[str]:
    """
    Expand abbreviations and synonym-like terms found in the query
    and/or in detected entity values.
    """
    query_norm = normalize_for_matching(query)
    expansion_candidates = set()

    # from raw query exact phrase hits
    for key, values in MEDICAL_SYNONYMS.items():
        if re.search(rf"\b{re.escape(key)}\b", query_norm):
            expansion_candidates.add(key)
            for v in values:
                expansion_candidates.add(v.lower())

    # from detected entity values
    for _, entity_values in detected_entities.items():
        for value in entity_values:
            if value in MEDICAL_SYNONYMS:
                expansion_candidates.add(value)
                for v in MEDICAL_SYNONYMS[value]:
                    expansion_candidates.add(v.lower())

    expansions = sorted(expansion_candidates)
    return expansions


def extract_time_filters(query: str) -> Dict[str, Any]:
    """
    Extract simple year-based filters from query text.

    Supported examples:
    - after 2020
    - since 2018
    - before 2015
    - from 2010 to 2020
    - between 2012 and 2019
    - recent / latest
    """
    query_norm = normalize_for_matching(query)
    filters: Dict[str, Any] = {
        "year_gte": None,
        "year_lte": None,
        "is_recent": False,
    }

    m = re.search(r"\bafter\s+(20\d{2}|19\d{2})\b", query_norm)
    if m:
        filters["year_gte"] = int(m.group(1)) + 1
        return filters

    m = re.search(r"\bsince\s+(20\d{2}|19\d{2})\b", query_norm)
    if m:
        filters["year_gte"] = int(m.group(1))
        return filters

    m = re.search(r"\bbefore\s+(20\d{2}|19\d{2})\b", query_norm)
    if m:
        filters["year_lte"] = int(m.group(1)) - 1
        return filters

    m = re.search(r"\bfrom\s+(20\d{2}|19\d{2})\s+to\s+(20\d{2}|19\d{2})\b", query_norm)
    if m:
        filters["year_gte"] = int(m.group(1))
        filters["year_lte"] = int(m.group(2))
        return filters

    m = re.search(r"\bbetween\s+(20\d{2}|19\d{2})\s+and\s+(20\d{2}|19\d{2})\b", query_norm)
    if m:
        filters["year_gte"] = int(m.group(1))
        filters["year_lte"] = int(m.group(2))
        return filters

    if re.search(r"\b(recent|latest|newest|new)\b", query_norm):
        filters["is_recent"] = True

    return filters


def normalize_keyword_token(text: str) -> str:
    """
    Normalize keyword-side text for lexical retrieval.
    Keep alphanumerics and internal spaces, remove most punctuation.
    """
    text = clean_text(text).lower()
    text = re.sub(r"[^a-z0-9\s]+", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def build_keyword_query(
    cleaned_query: str,
    detected_entities: Dict[str, List[str]],
    expanded_terms: List[str]
) -> str:
    """
    Build a keyword-style query string for lexical / hybrid retrieval.
    This version also removes punctuation noise such as '?' and ','.
    """
    parts: List[str] = [normalize_keyword_token(cleaned_query)]

    for entity_type in ["drug", "disease", "outcome", "abbreviation"]:
        for item in detected_entities.get(entity_type, []):
            normalized = normalize_keyword_token(item)
            if normalized:
                parts.append(normalized)

    for term in expanded_terms:
        normalized = normalize_keyword_token(term)
        if normalized:
            parts.append(normalized)

    # deduplicate while preserving order
    seen = set()
    ordered = []
    for item in parts:
        item = clean_text(item)
        if item and item not in seen:
            seen.add(item)
            ordered.append(item)

    return " ".join(ordered)


def build_vector_query(cleaned_query: str) -> str:
    return f"{BGE_QUERY_PREFIX}{cleaned_query}"


def build_expanded_query_variants(
    cleaned_query: str,
    expanded_terms: List[str]
) -> List[str]:
    """
    Generate a few alternative query variants.
    This is useful for future hybrid retrieval or reranking experiments.
    """
    variants = [cleaned_query]

    if expanded_terms:
        expanded_string = ", ".join(expanded_terms[:8])
        variants.append(f"{cleaned_query} related terms: {expanded_string}")

    return variants


def process_medical_query(query: str) -> Dict[str, Any]:
    original_query = str(query)
    cleaned_query = clean_text(query)
    detected_entities = detect_entities(cleaned_query)
    detected_entities = enrich_entities_with_canonical_terms(detected_entities)
    expanded_terms = expand_terms(cleaned_query, detected_entities)
    filters = extract_time_filters(cleaned_query)

    vector_query = build_vector_query(cleaned_query)
    keyword_query = build_keyword_query(cleaned_query, detected_entities, expanded_terms)
    query_variants = build_expanded_query_variants(cleaned_query, expanded_terms)

    return {
        "original_query": original_query,
        "cleaned_query": cleaned_query,
        "detected_entities": detected_entities,
        "expanded_terms": expanded_terms,
        "query_variants": query_variants,
        "vector_query": vector_query,
        "keyword_query": keyword_query,
        "filters": filters,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--query", required=True, help="User medical natural language query")
    args = parser.parse_args()

    result = process_medical_query(args.query)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()