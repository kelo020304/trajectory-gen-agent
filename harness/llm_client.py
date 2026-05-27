"""OpenAI-compatible LLM client wrapper for trajectory agent loops."""
from __future__ import annotations

import os


class LlmClient:
    """Thin chat-completions client; tests can inject a fake client."""

    def __init__(self, *, model: str = "gpt-5.5", client=None):
        self.model = model
        self.client = client or self._default_client()

    def complete(self, messages: list[dict], tools: list[dict] | None = None) -> dict:
        response = self.client.chat.completions.create(
            model=self.model,
            messages=messages,
            tools=tools or [],
            temperature=0,
        )
        message = response.choices[0].message
        return {
            "content": getattr(message, "content", "") or "",
            "tool_calls": getattr(message, "tool_calls", None) or [],
        }

    def _default_client(self):
        from openai import OpenAI

        base_url = os.environ.get("OPENROUTER_BASE_URL") or os.environ.get("OPENAI_BASE_URL")
        api_key = os.environ.get("OPENROUTER_API_KEY") or os.environ.get("OPENAI_API_KEY")
        if not api_key:
            raise RuntimeError("Set OPENROUTER_API_KEY or OPENAI_API_KEY for trajectory agent LLM calls.")
        return OpenAI(api_key=api_key, base_url=base_url) if base_url else OpenAI(api_key=api_key)

