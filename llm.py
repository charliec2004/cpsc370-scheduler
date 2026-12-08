"""Optional multi-provider LLM helper (Python 3.9+ standard library only).

Auto-detects Anthropic, OpenAI, Gemini, or local Ollama from environment / .env.
Every call is strictly timeout-bounded and returns parsed JSON dict or None
(falling back cleanly to deterministic scheduling logic on any error).
"""

from __future__ import annotations

import json
import os
import re
import urllib.request
from pathlib import Path
from typing import Any

HERE = Path(__file__).parent


def load_dotenv() -> None:
    """Load optional .env beside this module without overriding existing env vars."""
    env_path = HERE / ".env"
    if not env_path.exists():
        return
    try:
        for raw in env_path.read_text(encoding="utf-8").splitlines():
            line = raw.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            k, v = line.split("=", 1)
            k, v = k.strip(), v.strip().strip('"').strip("'")
            if k and k not in os.environ:
                os.environ[k] = v
    except Exception:
        pass


def load_prompt(name: str, default: str = "") -> str:
    path = HERE / "prompts" / name
    try:
        return path.read_text(encoding="utf-8").strip() if path.exists() else default
    except Exception:
        return default


def detect_provider() -> tuple[str, str, str] | None:
    """Return (provider, credential_or_host, model) if configured, else None."""
    if os.environ.get("SCHEDULER_DISABLE_LLM", "").lower() in ("1", "true", "yes"):
        return None
    forced = os.environ.get("LLM_PROVIDER", "").strip().lower()

    def _pick(name: str) -> tuple[str, str, str] | None:
        if name == "anthropic" and os.environ.get("ANTHROPIC_API_KEY"):
            return ("anthropic", os.environ["ANTHROPIC_API_KEY"], os.environ.get("ANTHROPIC_MODEL", "claude-haiku-4-5"))
        if name == "openai" and os.environ.get("OPENAI_API_KEY"):
            return ("openai", os.environ["OPENAI_API_KEY"], os.environ.get("OPENAI_MODEL", "gpt-4o-mini"))
        if name == "gemini" and (os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")):
            key = os.environ.get("GEMINI_API_KEY") or os.environ["GOOGLE_API_KEY"]
            return ("gemini", key, os.environ.get("GEMINI_MODEL", "gemini-2.5-flash"))
        if name == "ollama" and os.environ.get("OLLAMA_HOST"):
            return ("ollama", os.environ["OLLAMA_HOST"].rstrip("/"), os.environ.get("OLLAMA_MODEL", "llama3.2"))
        return None

    if forced:
        return _pick(forced)
    for name in ("anthropic", "openai", "gemini", "ollama"):
        found = _pick(name)
        if found:
            return found
    return None


def _extract_json(text: str) -> dict[str, Any] | None:
    s = (text or "").strip()
    if s.startswith("```"):
        s = re.sub(r"^```[a-zA-Z0-9_-]*\s*", "", s)
        s = re.sub(r"\s*```$", "", s).strip()
    try:
        val = json.loads(s)
        return val if isinstance(val, dict) else None
    except ValueError:
        m = re.search(r"\{.*\}", s, re.S)
        if m:
            try:
                val = json.loads(m.group(0))
                return val if isinstance(val, dict) else None
            except ValueError:
                return None
        return None


def call_json(
    system_prompt: str,
    user_prompt: str,
    *,
    max_tokens: int = 350,
    timeout: int = 12,
    provider_info: tuple[str, str, str] | None = None,
) -> dict[str, Any] | None:
    """Call configured LLM provider and return parsed JSON object, or None on error."""
    info = provider_info or detect_provider()
    if not info:
        return None
    provider, cred, model = info
    try:
        if provider == "anthropic":
            req = urllib.request.Request(
                "https://api.anthropic.com/v1/messages",
                data=json.dumps({
                    "model": model, "max_tokens": max_tokens, "system": system_prompt,
                    "messages": [{"role": "user", "content": user_prompt}],
                }).encode("utf-8"),
                headers={"x-api-key": cred, "anthropic-version": "2023-06-01", "content-type": "application/json"},
            )
            with urllib.request.urlopen(req, timeout=timeout) as r:
                raw = json.loads(r.read().decode("utf-8"))
            return _extract_json("".join(b.get("text", "") for b in raw.get("content", []) if b.get("type") == "text"))

        if provider == "openai":
            req = urllib.request.Request(
                "https://api.openai.com/v1/chat/completions",
                data=json.dumps({
                    "model": model, "max_tokens": max_tokens, "response_format": {"type": "json_object"},
                    "messages": [{"role": "system", "content": system_prompt}, {"role": "user", "content": user_prompt}],
                }).encode("utf-8"),
                headers={"Authorization": f"Bearer {cred}", "content-type": "application/json"},
            )
            with urllib.request.urlopen(req, timeout=timeout) as r:
                raw = json.loads(r.read().decode("utf-8"))
            return _extract_json(raw["choices"][0]["message"]["content"])

        if provider == "gemini":
            url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent?key={cred}"
            req = urllib.request.Request(
                url,
                data=json.dumps({
                    "system_instruction": {"parts": [{"text": system_prompt}]},
                    "contents": [{"parts": [{"text": user_prompt}]}],
                    "generationConfig": {"responseMimeType": "application/json", "maxOutputTokens": max_tokens},
                }).encode("utf-8"),
                headers={"content-type": "application/json"},
            )
            with urllib.request.urlopen(req, timeout=timeout) as r:
                raw = json.loads(r.read().decode("utf-8"))
            return _extract_json(raw["candidates"][0]["content"]["parts"][0]["text"])

        if provider == "ollama":
            req = urllib.request.Request(
                f"{cred}/api/chat",
                data=json.dumps({
                    "model": model, "stream": False, "format": "json",
                    "messages": [{"role": "system", "content": system_prompt}, {"role": "user", "content": user_prompt}],
                }).encode("utf-8"),
                headers={"content-type": "application/json"},
            )
            with urllib.request.urlopen(req, timeout=timeout) as r:
                raw = json.loads(r.read().decode("utf-8"))
            return _extract_json(raw.get("message", {}).get("content", ""))
    except Exception:
        return None
    return None
