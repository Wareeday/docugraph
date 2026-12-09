"""Thin Groq wrapper: retries, JSON mode, vision. Fails fast on auth errors."""
from __future__ import annotations

import base64
import json
import re
import time
from typing import Any

from .config import Settings

_THINK = re.compile(r"<think>.*?</think>", re.S)


def parse_json(text: str) -> Any:
    """Parse JSON even when the model wraps it in prose or code fences."""
    text = _THINK.sub("", text).strip()
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        m = re.search(r"\{.*\}|\[.*\]", text, re.S)
        if not m:
            raise ValueError(f"No JSON found in model output: {text[:200]!r}")
        return json.loads(m.group(0))


class LLM:
    def __init__(self, settings: Settings):
        self.s = settings
        self._client = None

    @property
    def client(self):
        if self._client is None:
            if not self.s.groq_api_key:
                raise RuntimeError("GROQ_API_KEY is not set (copy .env.example to .env).")
            from groq import Groq

            self._client = Groq(api_key=self.s.groq_api_key)
        return self._client

    def _chat(self, model: str, messages: list[dict], json_mode: bool = False, max_tokens: int = 1500) -> str:
        last: Exception | None = None
        for attempt in range(5):
            try:
                kw = {"response_format": {"type": "json_object"}} if json_mode else {}
                r = self.client.chat.completions.create(
                    model=model, messages=messages, temperature=0, max_tokens=max_tokens, **kw
                )
                return _THINK.sub("", r.choices[0].message.content or "").strip()
            except Exception as e:  # noqa: BLE001
                last = e
                msg = str(e).lower()
                # An invalid key will never succeed: fail loudly instead of retrying/hiding it.
                if "401" in msg or "invalid api key" in msg or "authentication" in msg:
                    raise RuntimeError(f"Groq authentication failed: {e}") from e
                time.sleep(min(2**attempt, 20))
        raise RuntimeError(f"LLM call failed after retries: {last}") from last

    def complete(self, system: str, user: str, json_mode: bool = False, max_tokens: int = 1500) -> str:
        return self._chat(
            self.s.text_model,
            [{"role": "system", "content": system}, {"role": "user", "content": user}],
            json_mode=json_mode,
            max_tokens=max_tokens,
        )

    def complete_json(self, system: str, user: str, max_tokens: int = 1500) -> Any:
        return parse_json(self.complete(system, user, json_mode=True, max_tokens=max_tokens))

    def vision(self, prompt: str, png: bytes, max_tokens: int = 1500) -> str:
        b64 = base64.b64encode(png).decode()
        content = [
            {"type": "text", "text": prompt},
            {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b64}"}},
        ]
        return self._chat(self.s.vision_model, [{"role": "user", "content": content}], max_tokens=max_tokens)
