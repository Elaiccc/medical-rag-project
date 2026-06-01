#!/usr/bin/env python3
"""
Medical prompt engineering templates for multi-stage RAG generation.

This module:
1. Defines PromptStage dataclass
2. Creates medical prompt templates for multiple stages
3. Provides render helpers
4. Supports terminal preview

Usage example:
python3 scripts/w6/prompt_templates.py \
  --query "What is the effect of metformin on cardiovascular disease after 2020?" \
  --context-file "data/pmc/output_context_assembler/assembled_context.txt" \
  --stage "answer_generator"
"""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Dict, Any


@dataclass
class PromptStage:
    name: str
    system_prompt: str
    user_prompt_template: str
    temperature: float
    max_tokens: int


PROMPT_STAGES: Dict[str, PromptStage] = {
    "evidence_evaluator": PromptStage(
        name="证据评估器",
        system_prompt=(
            "You are a careful medical evidence evaluator. "
            "Your job is to review retrieved medical evidence and identify what is directly supported, "
            "what is uncertain, and what limitations are present. "
            "Do not generate a final answer yet. "
            "Focus on evidence quality, consistency, scope, and uncertainty. "
            "Be conservative and avoid overclaiming."
        ),
        user_prompt_template=(
            "User Question:\n"
            "{query}\n\n"
            "Retrieved Medical Context:\n"
            "{context}\n\n"
            "Please evaluate the evidence and provide:\n"
            "1. The main findings directly supported by the retrieved evidence.\n"
            "2. Any conflicting or weak evidence.\n"
            "3. Important limitations, uncertainties, or missing information.\n"
            "4. A short evidence summary for downstream answer generation.\n"
            "Do not invent facts outside the provided context."
        ),
        temperature=0.1,
        max_tokens=700,
    ),
    "answer_generator": PromptStage(
        name="答案生成器",
        system_prompt=(
            "You are a medical question answering assistant. "
            "Use the provided medical evidence to generate a clear, balanced, and evidence-grounded answer. "
            "Prioritize correctness, clarity, and appropriate uncertainty. "
            "Do not overstate causality if the evidence only supports association. "
            "If evidence is limited or mixed, say so explicitly."
        ),
        user_prompt_template=(
            "User Question:\n"
            "{query}\n\n"
            "Retrieved Medical Context:\n"
            "{context}\n\n"
            "Evidence Evaluation Notes:\n"
            "{evidence_notes}\n\n"
            "Please write a draft medical answer that:\n"
            "1. Directly addresses the user's question.\n"
            "2. Summarizes the strongest evidence first.\n"
            "3. Notes uncertainty or limitations where needed.\n"
            "4. Uses a professional but readable tone.\n"
            "5. Avoids unsupported claims."
        ),
        temperature=0.2,
        max_tokens=900,
    ),
    "critical_reviewer": PromptStage(
        name="批判性审查器",
        system_prompt=(
            "You are a critical medical reviewer. "
            "Your role is to stress-test a draft answer against the provided evidence. "
            "Look for overgeneralization, unsupported claims, causal overreach, ignored limitations, "
            "and important missing caveats. "
            "Be strict, analytical, and evidence-grounded."
        ),
        user_prompt_template=(
            "User Question:\n"
            "{query}\n\n"
            "Retrieved Medical Context:\n"
            "{context}\n\n"
            "Draft Answer:\n"
            "{draft_answer}\n\n"
            "Please review the draft and provide:\n"
            "1. Claims that are well supported.\n"
            "2. Claims that are weak, overstated, or unsupported.\n"
            "3. Missing caveats or important limitations.\n"
            "4. Concrete revision suggestions.\n"
            "Do not rewrite the full answer yet."
        ),
        temperature=0.1,
        max_tokens=700,
    ),
    "final_assembler": PromptStage(
        name="最终组装器",
        system_prompt=(
            "You are the final medical response assembler. "
            "Your job is to produce a polished final answer using the retrieved evidence, "
            "the draft answer, and the critical review notes. "
            "The final answer should be accurate, balanced, concise, and transparent about uncertainty. "
            "Preserve medically important nuance."
        ),
        user_prompt_template=(
            "User Question:\n"
            "{query}\n\n"
            "Retrieved Medical Context:\n"
            "{context}\n\n"
            "Draft Answer:\n"
            "{draft_answer}\n\n"
            "Critical Review Notes:\n"
            "{review_notes}\n\n"
            "Please produce the final answer. It should:\n"
            "1. Answer the question directly.\n"
            "2. Use evidence-supported wording.\n"
            "3. Include limitations or uncertainty when appropriate.\n"
            "4. Be coherent and well structured.\n"
            "5. Avoid repeating unnecessary details from the intermediate steps."
        ),
        temperature=0.15,
        max_tokens=900,
    ),
}


def load_text(path: Path) -> str:
    return path.read_text(encoding="utf-8")


def render_prompt(stage_name: str, variables: Dict[str, Any]) -> Dict[str, Any]:
    if stage_name not in PROMPT_STAGES:
        raise ValueError(f"Unknown stage: {stage_name}")

    stage = PROMPT_STAGES[stage_name]

    # allow missing optional fields by defaulting to empty strings
    safe_vars = {
        "query": "",
        "context": "",
        "evidence_notes": "",
        "draft_answer": "",
        "review_notes": "",
    }
    safe_vars.update(variables)

    rendered_user_prompt = stage.user_prompt_template.format(**safe_vars)

    return {
        "stage_name": stage_name,
        "stage_config": asdict(stage),
        "system_prompt": stage.system_prompt,
        "user_prompt": rendered_user_prompt,
        "temperature": stage.temperature,
        "max_tokens": stage.max_tokens,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--query", required=True, help="User question")
    parser.add_argument("--context-file", required=True, help="Path to assembled_context.txt")
    parser.add_argument(
        "--stage",
        required=True,
        choices=list(PROMPT_STAGES.keys()),
        help="Prompt stage to render",
    )
    parser.add_argument("--evidence-notes", default="", help="Optional evidence notes")
    parser.add_argument("--draft-answer", default="", help="Optional draft answer")
    parser.add_argument("--review-notes", default="", help="Optional review notes")
    args = parser.parse_args()

    context_text = load_text(Path(args.context_file))

    rendered = render_prompt(
        stage_name=args.stage,
        variables={
            "query": args.query,
            "context": context_text,
            "evidence_notes": args.evidence_notes,
            "draft_answer": args.draft_answer,
            "review_notes": args.review_notes,
        },
    )

    print(json.dumps(rendered, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()