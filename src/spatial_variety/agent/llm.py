"""Chat with an OpenAI-compatible server (vLLM serving Qwen) using forced tool calls.

Measured on this machine: forced tool calls return valid arguments, while `response_format`
json_schema ran to the token limit and favoured the first enum value, so only tool calls are used.
"""

import json
import time
from dataclasses import dataclass, field
from typing import Protocol

from spatial_variety.agent.trace import Trace


@dataclass
class ToolCall:
    id: str
    name: str
    arguments: dict | None  # None when the model sent text that is not JSON
    raw: str = ""


@dataclass
class Reply:
    content: str | None
    tool_calls: list[ToolCall] = field(default_factory=list)
    seconds: float = 0.0
    completion_tokens: int = 0


class ChatModel(Protocol):
    def chat(self, messages: list[dict], tools: list[dict], stage: str) -> Reply: ...


@dataclass
class LLMSettings:
    base_url: str = "http://localhost:8000/v1"
    model: str = "Inferact/Qwen3.8-27B-NVFP4"
    api_key: str = "EMPTY"
    temperature: float = 0.3
    max_tokens: int = 1024
    timeout_s: float = 300
    enable_thinking: bool = False

    @classmethod
    def from_config(cls, config: dict) -> "LLMSettings":
        """Config `llm:` section; SV_LLM_URL / SV_LLM_MODEL override it (e.g. a server on another machine)."""
        import os

        known = cls.__dataclass_fields__
        values = {k: v for k, v in config.get("llm", {}).items() if k in known}
        if os.environ.get("SV_LLM_URL"):
            values["base_url"] = os.environ["SV_LLM_URL"]
        if os.environ.get("SV_LLM_MODEL"):
            values["model"] = os.environ["SV_LLM_MODEL"]
        return cls(**values)


class LLMUnavailable(RuntimeError):
    pass


def preflight(settings: LLMSettings, timeout_s: float = 10) -> list[str]:
    """Check the server answers and serves the configured model; returns the served model ids."""
    import urllib.error
    import urllib.request

    url = settings.base_url.rstrip("/") + "/models"
    try:
        req = urllib.request.Request(url, headers={"Authorization": f"Bearer {settings.api_key}"})
        with urllib.request.urlopen(req, timeout=timeout_s) as resp:
            models = [m["id"] for m in json.load(resp).get("data", [])]
    except (urllib.error.URLError, OSError, ValueError) as e:
        raise LLMUnavailable(
            f"cannot reach the LLM at {url}: {e}. Check the IP and port, that the server listens on "
            f"0.0.0.0 (not 127.0.0.1), and that the firewall lets this machine in.") from e
    if settings.model not in models:
        raise LLMUnavailable(f"the server at {settings.base_url} serves {models}, not {settings.model!r}; "
                             f"set SV_LLM_MODEL or llm.model")
    return models


class OpenAIChat:
    def __init__(self, settings: LLMSettings, trace: Trace | None = None):
        from openai import OpenAI

        self.s = settings
        self.client = OpenAI(base_url=settings.base_url, api_key=settings.api_key, timeout=settings.timeout_s)
        self.trace = trace

    def chat(self, messages: list[dict], tools: list[dict], stage: str) -> Reply:
        t0 = time.time()
        resp = self.client.chat.completions.create(
            model=self.s.model, messages=messages, tools=tools, tool_choice="required",
            temperature=self.s.temperature, max_tokens=self.s.max_tokens,
            extra_body={"chat_template_kwargs": {"enable_thinking": self.s.enable_thinking}},
        )
        msg = resp.choices[0].message
        calls = []
        for tc in msg.tool_calls or []:
            raw = tc.function.arguments or "{}"
            try:
                args = json.loads(raw)
                args = args if isinstance(args, dict) else None
            except json.JSONDecodeError:
                args = None
            calls.append(ToolCall(id=tc.id, name=tc.function.name, arguments=args, raw=raw))
        reply = Reply(content=msg.content, tool_calls=calls, seconds=round(time.time() - t0, 2),
                      completion_tokens=getattr(resp.usage, "completion_tokens", 0) or 0)
        if self.trace:
            self.trace.write("llm", stage=stage, seconds=reply.seconds, tokens=reply.completion_tokens,
                             content=reply.content, calls=[{"name": c.name, "args": c.arguments or c.raw} for c in calls])
        return reply
