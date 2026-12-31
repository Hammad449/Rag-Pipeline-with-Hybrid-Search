"""A small client for any OpenAI-compatible chat API (Gemini, Groq, GitHub Models...).

Switch providers by editing .env, not code. Two things keep us inside free limits:
- a disk cache: the same prompt is never sent twice, so re-running the
  benchmark after changing only the scoring code costs nothing;
- a rate limiter + retries: we wait between calls and back off on HTTP 429.
"""

from __future__ import annotations

import hashlib
import json
import os
import time
from dataclasses import dataclass
from pathlib import Path

GEMINI_BASE_URL = "https://generativelanguage.googleapis.com/v1beta/openai/"
DEFAULT_MODEL = "gemini-3.8-flash"
ROOT = Path(__file__).resolve().parents[3]


@dataclass
class LLMConfig:
    api_key: str
    base_url: str = GEMINI_BASE_URL
    model: str = DEFAULT_MODEL
    temperature: float = 0.0
    rpm: int = 10  # requests per minute we allow ourselves

    @classmethod
    def from_env(cls) -> "LLMConfig":
        from dotenv import load_dotenv

        load_dotenv(ROOT / ".env")
        key = os.getenv("LLM_API_KEY") or os.getenv("GEMINI_API_KEY")
        if not key:
            raise RuntimeError("No API key: copy .env.example to .env and set LLM_API_KEY")
        return cls(
            api_key=key,
            base_url=os.getenv("LLM_BASE_URL", GEMINI_BASE_URL),
            model=os.getenv("LLM_MODEL", DEFAULT_MODEL),
            rpm=int(os.getenv("LLM_RPM", "10")),
        )


class LLMClient:
    def __init__(self, config: LLMConfig, cache_path: Path | None = ROOT / "data" / "cache" / "llm.jsonl"):
        from openai import OpenAI

        self.config = config
        self.client = OpenAI(api_key=config.api_key, base_url=config.base_url)
        self.cache_path = cache_path
        self.cache: dict[str, str] = {}
        if cache_path and cache_path.exists():
            for line in cache_path.read_text(encoding="utf-8").splitlines():
                row = json.loads(line)
                self.cache[row["key"]] = row["response"]
        self._last_call = 0.0

    @property
    def model(self) -> str:
        return self.config.model

    def _key(self, system: str, user: str) -> str:
        blob = json.dumps([self.config.model, self.config.temperature, system, user])
        return hashlib.sha256(blob.encode("utf-8")).hexdigest()

    def complete(self, system: str, user: str) -> str:
        key = self._key(system, user)
        if key in self.cache:
            return self.cache[key]
        response = self._call_with_retries(system, user)
        self.cache[key] = response
        if self.cache_path:
            self.cache_path.parent.mkdir(parents=True, exist_ok=True)
            with self.cache_path.open("a", encoding="utf-8") as f:
                f.write(json.dumps({"key": key, "response": response}) + "\n")
        return response

    def _call_with_retries(self, system: str, user: str, max_tries: int = 5) -> str:
        from openai import RateLimitError

        for attempt in range(max_tries):
            wait = 60 / self.config.rpm - (time.time() - self._last_call)
            if wait > 0:
                time.sleep(wait)
            self._last_call = time.time()
            try:
                out = self.client.chat.completions.create(
                    model=self.config.model,
                    temperature=self.config.temperature,
                    messages=[{"role": "system", "content": system},
                              {"role": "user", "content": user}],
                )
                return out.choices[0].message.content or ""
            except RateLimitError:
                if attempt == max_tries - 1:
                    raise
                time.sleep(min(60, 5 * 2 ** attempt))  # 5s, 10s, 20s, 40s
        raise RuntimeError("unreachable")
