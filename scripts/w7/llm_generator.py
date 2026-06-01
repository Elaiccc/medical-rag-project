#!/usr/bin/env python3
"""
Local LLM generator using Ollama.

This module:
1. Connects to local Ollama server
2. Sends staged prompts with system + user prompt
3. Supports temperature and max_tokens control
4. Extracts JSON-like output when possible
5. Supports single generation and batch generation

Usage example:
python3 scripts/w7/llm_generator.py \
  --model-name "qwen3:8b" \
  --base-url "http://localhost:11434" \
  --system-prompt "You are a helpful assistant." \
  --user-prompt "Return a JSON object with key answer."
"""

from __future__ import annotations

import argparse
import json
import re
import time
from dataclasses import dataclass, asdict
from typing import Dict, Any, List, Optional

import requests


@dataclass
class GenerationResult:
    success: bool
    raw_text: str
    parsed_json: Optional[Dict[str, Any]]
    latency_seconds: float
    model_name: str
    error: Optional[str] = None
    debug_info: Optional[Dict[str, Any]] = None


class LLMGenerator:
    def __init__(
        self,
        model_name: str = "qwen3:8b",
        base_url: str = "http://localhost:11434",
        timeout: int = 120,
        default_temperature: float = 0.2,
        default_max_tokens: int = 800,
    ):
        self.model_name = model_name
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout
        self.default_temperature = default_temperature
        self.default_max_tokens = default_max_tokens

    # -------------------------------------------------
    # Connection test
    # -------------------------------------------------
    def test_connection(self) -> Dict[str, Any]:
        url = f"{self.base_url}/api/tags"
        try:
            resp = requests.get(url, timeout=self.timeout)
            resp.raise_for_status()
            payload = resp.json()

            available_models = [m.get("name") for m in payload.get("models", [])]
            return {
                "success": True,
                "available_models": available_models,
                "target_model_found": self.model_name in available_models,
            }
        except Exception as e:
            return {
                "success": False,
                "available_models": [],
                "target_model_found": False,
                "error": str(e),
            }

    # -------------------------------------------------
    # Prompt builder
    # -------------------------------------------------
    def build_messages(
        self,
        system_prompt: str,
        user_prompt: str,
        require_json: bool = False,
    ) -> List[Dict[str, str]]:
        if require_json:
            user_prompt = (
                user_prompt
                + "\n\n"
                + "Return the final result in valid JSON format only. "
                  "Do not add markdown fences. "
                  "Do not include any explanation before or after the JSON. "
                  "Ensure all braces, brackets, commas, and quotes are complete."
            )

        messages = []
        if system_prompt.strip():
            messages.append({"role": "system", "content": system_prompt.strip()})
        messages.append({"role": "user", "content": user_prompt.strip()})
        return messages

    # -------------------------------------------------
    # Raw generation
    # -------------------------------------------------
    def generate(
        self,
        user_prompt: str,
        system_prompt: str = "",
        temperature: Optional[float] = None,
        max_tokens: Optional[int] = None,
        require_json: bool = False,
    ) -> GenerationResult:
        if temperature is None:
            temperature = self.default_temperature
        if max_tokens is None:
            max_tokens = self.default_max_tokens

        url = f"{self.base_url}/api/chat"
        messages = self.build_messages(
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            require_json=require_json,
        )

        payload = {
            "model": self.model_name,
            "messages": messages,
            "stream": False,
            "think": False,
            "options": {
                "temperature": temperature,
                "num_predict": max_tokens,
            },
        }

        start = time.time()
        try:
            resp = requests.post(url, json=payload, timeout=self.timeout)
            resp.raise_for_status()
            data = resp.json()
            latency = time.time() - start

            if isinstance(data, dict):
                message_obj = data.get("message", {})
                if not isinstance(message_obj, dict):
                    message_obj = {}

                raw_text = (
                    message_obj.get("content")
                    or data.get("response")
                    or data.get("content")
                    or ""
                )

                thinking_text = message_obj.get("thinking", "")
                done_reason = data.get("done_reason")
            else:
                raw_text = ""
                thinking_text = ""
                done_reason = None

            parsed_json = None
            if require_json and raw_text:
                parsed_json = self.extract_json(raw_text)

            debug_info = {
                "done_reason": done_reason,
                "has_content": bool(raw_text),
                "has_thinking": bool(thinking_text),
                "thinking_preview": thinking_text[:300] if thinking_text else "",
            }

            return GenerationResult(
                success=True,
                raw_text=raw_text,
                parsed_json=parsed_json,
                latency_seconds=latency,
                model_name=self.model_name,
                debug_info=debug_info,
            )

        except Exception as e:
            latency = time.time() - start
            return GenerationResult(
                success=False,
                raw_text="",
                parsed_json=None,
                latency_seconds=latency,
                model_name=self.model_name,
                error=str(e),
                debug_info=None,
            )

    # -------------------------------------------------
    # JSON extraction and lightweight repair
    # -------------------------------------------------
    def extract_json(self, text: str) -> Optional[Dict[str, Any]]:
        if not text or not text.strip():
            return None

        text = text.strip()

        # remove markdown fences if present
        text = re.sub(r"^```json\s*", "", text, flags=re.IGNORECASE)
        text = re.sub(r"^```\s*", "", text)
        text = re.sub(r"\s*```$", "", text)

        # try direct parse first
        try:
            obj = json.loads(text)
            if isinstance(obj, dict):
                return obj
        except Exception:
            pass

        # try to find first {...} block
        match = re.search(r"\{.*\}", text, flags=re.DOTALL)
        if not match:
            return None

        candidate = match.group(0).strip()

        # lightweight repairs
        candidate = self._repair_json_string(candidate)

        try:
            obj = json.loads(candidate)
            if isinstance(obj, dict):
                return obj
        except Exception:
            return None

        return None

    def _repair_json_string(self, s: str) -> str:
        # remove trailing commas before } or ]
        s = re.sub(r",\s*([}\]])", r"\1", s)

        # balance braces if obviously missing
        open_braces = s.count("{")
        close_braces = s.count("}")
        if close_braces < open_braces:
            s += "}" * (open_braces - close_braces)

        open_brackets = s.count("[")
        close_brackets = s.count("]")
        if close_brackets < open_brackets:
            s += "]" * (open_brackets - close_brackets)

        return s

    # -------------------------------------------------
    # Batch generation
    # -------------------------------------------------
    def batch_generate(
        self,
        prompt_items: List[Dict[str, Any]],
        require_json: bool = False,
    ) -> List[GenerationResult]:
        results: List[GenerationResult] = []

        for item in prompt_items:
            result = self.generate(
                user_prompt=item.get("user_prompt", ""),
                system_prompt=item.get("system_prompt", ""),
                temperature=item.get("temperature", self.default_temperature),
                max_tokens=item.get("max_tokens", self.default_max_tokens),
                require_json=require_json,
            )
            results.append(result)

        return results


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-name", default="qwen3:8b")
    parser.add_argument("--base-url", default="http://localhost:11434")
    parser.add_argument("--timeout", type=int, default=120)
    parser.add_argument("--system-prompt", required=True)
    parser.add_argument("--user-prompt", required=True)
    parser.add_argument("--temperature", type=float, default=0.2)
    parser.add_argument("--max-tokens", type=int, default=800)
    parser.add_argument("--require-json", action="store_true")
    args = parser.parse_args()

    generator = LLMGenerator(
        model_name=args.model_name,
        base_url=args.base_url,
        timeout=args.timeout,
        default_temperature=args.temperature,
        default_max_tokens=args.max_tokens,
    )

    print("Testing connection...")
    connection_info = generator.test_connection()
    print(json.dumps(connection_info, ensure_ascii=False, indent=2))

    if not connection_info.get("success"):
        return

    print("Running generation...")
    result = generator.generate(
        user_prompt=args.user_prompt,
        system_prompt=args.system_prompt,
        temperature=args.temperature,
        max_tokens=args.max_tokens,
        require_json=args.require_json,
    )

    output = {
        "success": result.success,
        "model_name": result.model_name,
        "latency_seconds": result.latency_seconds,
        "error": result.error,
        "raw_text": result.raw_text,
        "parsed_json": result.parsed_json,
        "debug_info": result.debug_info,
    }

    print(json.dumps(output, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()