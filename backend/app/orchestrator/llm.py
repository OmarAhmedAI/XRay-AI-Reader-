"""Optional multi-provider LLM client (Anthropic / OpenAI / Gemini) using httpx with graceful fallback."""

from __future__ import annotations

import logging
import os

import httpx

log = logging.getLogger(__name__)


class SimpleLLMClient:
    """Lightweight HTTP client for Anthropic, OpenAI, or Gemini when an API key is configured."""

    def __init__(self, provider: str, api_key: str, model: str, timeout: float = 20.0) -> None:
        self.provider = provider
        self.api_key = api_key
        self.model = model
        self.timeout = timeout

    def generate(self, system_prompt: str, user_prompt: str) -> str:
        if self.provider == "anthropic":
            resp = httpx.post(
                "https://api.anthropic.com/v1/messages",
                headers={
                    "x-api-key": self.api_key,
                    "anthropic-version": "2023-06-01",
                    "content-type": "application/json",
                },
                json={
                    "model": self.model,
                    "max_tokens": 700,
                    "temperature": 0,
                    "system": system_prompt,
                    "messages": [{"role": "user", "content": user_prompt}],
                },
                timeout=self.timeout,
            )
            resp.raise_for_status()
            data = resp.json()
            return "".join(b.get("text", "") for b in data.get("content", []) if b.get("type") == "text").strip()

        if self.provider == "openai":
            resp = httpx.post(
                "https://api.openai.com/v1/chat/completions",
                headers={"Authorization": f"Bearer {self.api_key}", "content-type": "application/json"},
                json={
                    "model": self.model,
                    "temperature": 0,
                    "max_tokens": 700,
                    "messages": [
                        {"role": "system", "content": system_prompt},
                        {"role": "user", "content": user_prompt},
                    ],
                },
                timeout=self.timeout,
            )
            resp.raise_for_status()
            return resp.json()["choices"][0]["message"]["content"].strip()

        if self.provider == "gemini":
            url = f"https://generativelanguage.googleapis.com/v1beta/models/{self.model}:generateContent?key={self.api_key}"
            resp = httpx.post(
                url,
                json={
                    "systemInstruction": {"parts": [{"text": system_prompt}]},
                    "contents": [{"role": "user", "parts": [{"text": user_prompt}]}],
                    "generationConfig": {"temperature": 0, "maxOutputTokens": 700},
                },
                timeout=self.timeout,
            )
            resp.raise_for_status()
            parts = resp.json()["candidates"][0]["content"]["parts"]
            return "".join(p.get("text", "") for p in parts).strip()

        raise ValueError(f"Unsupported provider: {self.provider}")


def get_llm_client() -> SimpleLLMClient | None:
    """Detect configured LLM API key from environment, or return None for template mode."""
    if key := os.getenv("ANTHROPIC_API_KEY"):
        return SimpleLLMClient("anthropic", key, os.getenv("LLM_MODEL", "claude-3-5-sonnet-latest"))
    if key := os.getenv("OPENAI_API_KEY"):
        return SimpleLLMClient("openai", key, os.getenv("OPENAI_MODEL", "gpt-4o-mini"))
    if key := os.getenv("GEMINI_API_KEY"):
        return SimpleLLMClient("gemini", key, os.getenv("GEMINI_MODEL", "gemini-2.0-flash"))
    return None
