#!/usr/bin/env python3
"""
Generation cache for medical RAG pipeline.

This module:
1. Builds cache keys from query + context + stage + model settings
2. Stores generation results in local JSON cache
3. Supports TTL expiration
4. Only caches low-temperature generations
5. Limits cache size to avoid uncontrolled growth
"""

from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path
from typing import Dict, Any, Optional, List


class GenerationCache:
    def __init__(
        self,
        cache_dir: str = "data/pmc/generation_cache",
        ttl_seconds: int = 7 * 24 * 3600,
        max_entries: int = 500,
        cache_temperature_threshold: float = 0.3,
    ):
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)

        self.ttl_seconds = ttl_seconds
        self.max_entries = max_entries
        self.cache_temperature_threshold = cache_temperature_threshold
        self.index_file = self.cache_dir / "cache_index.json"

        if not self.index_file.exists():
            self._save_index({})

    # -------------------------------------------------
    # Index helpers
    # -------------------------------------------------
    def _load_index(self) -> Dict[str, Any]:
        if not self.index_file.exists():
            return {}
        with open(self.index_file, "r", encoding="utf-8") as f:
            return json.load(f)

    def _save_index(self, index: Dict[str, Any]) -> None:
        with open(self.index_file, "w", encoding="utf-8") as f:
            json.dump(index, f, ensure_ascii=False, indent=2)

    # -------------------------------------------------
    # Key design
    # -------------------------------------------------
    def build_cache_key(
        self,
        query: str,
        context: str,
        stage_name: str,
        model_name: str,
        temperature: float,
        max_tokens: int,
    ) -> str:
        payload = {
            "query": query,
            "context": context,
            "stage_name": stage_name,
            "model_name": model_name,
            "temperature": temperature,
            "max_tokens": max_tokens,
        }
        raw = json.dumps(payload, sort_keys=True, ensure_ascii=False)
        return hashlib.sha256(raw.encode("utf-8")).hexdigest()

    # -------------------------------------------------
    # TTL / eviction
    # -------------------------------------------------
    def _is_expired(self, created_at: float) -> bool:
        return (time.time() - created_at) > self.ttl_seconds

    def _evict_if_needed(self) -> None:
        index = self._load_index()
        items = list(index.items())

        # remove expired first
        changed = False
        for key, meta in list(items):
            if self._is_expired(meta.get("created_at", 0)):
                cache_file = self.cache_dir / meta["filename"]
                if cache_file.exists():
                    cache_file.unlink()
                del index[key]
                changed = True

        if changed:
            self._save_index(index)

        # enforce size limit
        index = self._load_index()
        if len(index) <= self.max_entries:
            return

        sorted_items = sorted(
            index.items(),
            key=lambda x: x[1].get("created_at", 0)
        )

        while len(sorted_items) > self.max_entries:
            key, meta = sorted_items.pop(0)
            cache_file = self.cache_dir / meta["filename"]
            if cache_file.exists():
                cache_file.unlink()
            del index[key]

        self._save_index(index)

    # -------------------------------------------------
    # Get / set
    # -------------------------------------------------
    def get(self, cache_key: str) -> Optional[Dict[str, Any]]:
        self._evict_if_needed()
        index = self._load_index()

        if cache_key not in index:
            return None

        meta = index[cache_key]
        if self._is_expired(meta.get("created_at", 0)):
            return None

        cache_file = self.cache_dir / meta["filename"]
        if not cache_file.exists():
            return None

        with open(cache_file, "r", encoding="utf-8") as f:
            return json.load(f)

    def set(
        self,
        cache_key: str,
        data: Dict[str, Any],
        temperature: float,
    ) -> bool:
        # only cache low-temperature outputs
        if temperature > self.cache_temperature_threshold:
            return False

        self._evict_if_needed()
        index = self._load_index()

        filename = f"{cache_key}.json"
        cache_file = self.cache_dir / filename

        with open(cache_file, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=2)

        index[cache_key] = {
            "filename": filename,
            "created_at": time.time(),
            "temperature": temperature,
        }
        self._save_index(index)
        self._evict_if_needed()
        return True