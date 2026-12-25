"""Text generation behind one small interface, so any role can use Claude or an open model."""

import json
import re
from dataclasses import dataclass

import anthropic
import httpx

from . import config
from .errors import StudioError


@dataclass
class Reply:
    data: dict
    model: str
    input_tokens: int = 0
    output_tokens: int = 0


class ClaudeProvider:
    # Models that accept server-side fallbacks when a safety classifier declines a request.
    FALLBACK_PREFIXES = ("claude-opus-5", "claude-sonnet-5-5", "claude-sonnet-5-6", "claude-fable-5")

    def __init__(self, model: str, client=None):
        self.model = model
        # With no key given, the SDK also finds an `ant auth login` profile by itself.
        key = config.get_secret("anthropic")
        self.client = client or (anthropic.Anthropic(api_key=key) if key else anthropic.Anthropic())

    def json(self, system: str, user: str, schema: dict, max_tokens: int = 16000) -> Reply:
        request = dict(
            model=self.model,
            max_tokens=max_tokens,
            system=system,
            messages=[{"role": "user", "content": user}],
            output_config={"effort": "medium", "format": {"type": "json_schema", "schema": schema}},
        )
        try:
            if self.model.startswith(self.FALLBACK_PREFIXES):
                msg = self.client.beta.messages.create(
                    betas=["server-side-fallback-2026-07-01"], fallbacks="default", **request
                )
            else:
                msg = self.client.messages.create(**request)
        except anthropic.AuthenticationError as exc:
            raise StudioError("Anthropic rejected the API key. Check it in Settings.") from exc
        except anthropic.PermissionDeniedError as exc:
            raise StudioError(f"This Anthropic key can't use {self.model}.") from exc
        except anthropic.NotFoundError as exc:
            raise StudioError(f"Anthropic has no model called {self.model}. Check Settings.") from exc
        except anthropic.RateLimitError as exc:
            raise StudioError("Anthropic's rate limit was reached, even after retries. Try again shortly.") from exc
        except anthropic.APIStatusError as exc:
            raise StudioError(f"Anthropic returned an error ({exc.status_code}): {exc.message}") from exc
        except anthropic.APIConnectionError as exc:
            raise StudioError("Could not reach Anthropic. Check your connection.") from exc
        except anthropic.AnthropicError as exc:
            raise StudioError("No Anthropic credentials found. Add an API key in Settings.") from exc
        except TypeError as exc:  # raised by the SDK when no credential resolves at request time
            if "authentication" not in str(exc).lower():
                raise
            raise StudioError("No Anthropic credentials found. Add an API key in Settings.") from exc

        if msg.stop_reason == "refusal":
            raise SkipItem("Claude declined this request.")
        if msg.stop_reason in ("max_tokens", "schema_enforcement_failed"):
            raise SkipItem(f"Claude's reply was unusable ({msg.stop_reason}).")
        text = "".join(b.text for b in msg.content if b.type == "text")
        return Reply(parse_json(text), msg.model, msg.usage.input_tokens, msg.usage.output_tokens)


class OpenAICompatibleProvider:
    """Any server that speaks the chat-completions format: Ollama, vLLM, LM Studio, OpenAI."""

    def __init__(self, model: str, base_url: str, transport=None):
        if not base_url:
            raise StudioError("Set the server address for the OpenAI-compatible provider in Settings.")
        self.model = model
        headers = {}
        if key := config.get_secret("openai_compatible"):
            headers["Authorization"] = f"Bearer {key}"
        self.client = httpx.Client(base_url=base_url.rstrip("/"), headers=headers, timeout=600, transport=transport)

    def json(self, system: str, user: str, schema: dict, max_tokens: int = 16000) -> Reply:
        # Servers differ in which structured-output option they support, so ask in the prompt.
        system = f"{system}\n\nReply with one JSON object and nothing else. It must match this JSON schema:\n"
        system += json.dumps(schema)
        messages = [{"role": "system", "content": system}, {"role": "user", "content": user}]
        try:
            res = self.client.post("/chat/completions", json={"model": self.model, "messages": messages})
            res.raise_for_status()
            body = res.json()
            text = body["choices"][0]["message"]["content"] or ""
        except httpx.HTTPStatusError as exc:
            detail = exc.response.text[:300]
            raise StudioError(f"The model server returned {exc.response.status_code}: {detail}") from exc
        except httpx.HTTPError as exc:
            raise StudioError(f"Could not reach the model server at {self.client.base_url}.") from exc
        except (KeyError, IndexError, TypeError, ValueError) as exc:
            raise StudioError("The model server's reply was not in the chat-completions format.") from exc
        usage = body.get("usage") or {}
        return Reply(
            parse_json(text), self.model, usage.get("prompt_tokens", 0) or 0, usage.get("completion_tokens", 0) or 0
        )


class SkipItem(Exception):
    """One request failed in a way that should not stop the whole job."""


def parse_json(text: str) -> dict:
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.S)
    start = text.find("{")
    if start < 0:
        raise SkipItem("The reply contained no JSON.")
    try:
        value, _ = json.JSONDecoder().raw_decode(text[start:])
    except json.JSONDecodeError as exc:
        raise SkipItem("The reply was not valid JSON.") from exc
    return value


def provider(role: str):
    cfg = config.llm(role)
    if cfg["provider"] == "anthropic":
        return ClaudeProvider(cfg["model"])
    return OpenAICompatibleProvider(cfg["model"], cfg["base_url"])
