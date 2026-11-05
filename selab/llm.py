"""Minimal OpenAI-compatible chat client (stdlib only)."""

from __future__ import annotations

import argparse
import json
import os
import time
import urllib.error
import urllib.request
from pathlib import Path


class Reply(str):
    """A model's reply text, which also says why it ended: "length" means it hit the token limit."""

    finish_reason: str | None = None


class Llm:
    def __init__(self, base_url: str, model: str, api_key: str | None = None, timeout: float = 120):
        self.url = base_url.rstrip("/") + "/chat/completions"
        self.model = model
        self.api_key = api_key or os.environ.get("SETR_LLM_API_KEY", "")
        self.timeout = timeout

    @staticmethod
    def from_config(path: str | Path) -> Llm:
        """Load the `chat` section ({base_url, model, api_key?, timeout_s?}) of a JSON config."""
        chat = json.loads(Path(path).read_text())["chat"]
        return Llm(chat["base_url"], chat["model"], chat.get("api_key"), chat.get("timeout_s", 120))

    def complete(self, prompt: str, max_tokens: int = 8000, retries: int = 3) -> Reply:
        body = json.dumps(
            {
                "model": self.model,
                "messages": [{"role": "user", "content": prompt}],
                "max_tokens": max_tokens,
                "temperature": 0,
            }
        ).encode()
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        for attempt in range(retries):
            try:
                req = urllib.request.Request(self.url, body, headers)
                with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                    choice = json.load(resp)["choices"][0]
                    reply = Reply((choice["message"].get("content") or "").strip())
                    reply.finish_reason = choice.get("finish_reason")
                    return reply
            except (urllib.error.URLError, TimeoutError) as e:
                transient = not isinstance(e, urllib.error.HTTPError) or e.code in (429, 500, 502, 503, 504)
                if not transient or attempt == retries - 1:
                    raise
                time.sleep(2**attempt)
        raise AssertionError("unreachable")


def add_llm_args(ap: argparse.ArgumentParser) -> None:
    ap.add_argument("--llm-config", help="JSON config with a `chat` section (e.g. chat.config.json)")
    ap.add_argument("--llm-base-url")
    ap.add_argument("--llm-model")


def llm_from_args(args: argparse.Namespace) -> Llm | None:
    if args.llm_config:
        return Llm.from_config(args.llm_config)
    if args.llm_base_url:
        return Llm(args.llm_base_url, args.llm_model)
    return None
