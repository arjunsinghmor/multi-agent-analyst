"""
Thin wrapper over the Messages API, plus the generic agent loop.

This is the whole "framework". Everything else is prompts and plumbing.
"""

import json
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

from anthropic import Anthropic

client = Anthropic(api_key=os.environ["ANTHROPIC_API_KEY"])

# Cheap models for the grunt work, stronger ones where judgment matters.
PLANNER_MODEL = "claude-opus-5"
ANALYST_MODEL = "claude-sonnet-5"
CRITIC_MODEL = "claude-opus-5"
SYNTH_MODEL = "claude-sonnet-5"

MAX_TOOL_TURNS = 8


@dataclass
class Usage:
    input_tokens: int = 0
    output_tokens: int = 0

    def add(self, u) -> None:
        self.input_tokens += u.input_tokens
        self.output_tokens += u.output_tokens


@dataclass
class AgentRun:
    """Everything one agent did. Log these — you'll need them for debugging."""
    role: str
    text: str
    transcript: list[dict] = field(default_factory=list)
    usage: Usage = field(default_factory=Usage)
    tool_calls: list[dict] = field(default_factory=list)


def call(
    *,
    role: str,
    model: str,
    system: str,
    prompt: str,
    tools: list[dict] | None = None,
    tool_impls: dict[str, Callable[[dict], str]] | None = None,
    log_dir: Path | None = None,
) -> AgentRun:
    """
    Run one agent to completion.

    If `tools` is given, loops: model emits tool_use -> we execute it ->
    we hand back tool_result -> repeat, until the model stops asking.
    """
    tools = tools or []
    tool_impls = tool_impls or {}
    messages: list[dict] = [{"role": "user", "content": prompt}]
    run = AgentRun(role=role, text="")

    for turn in range(MAX_TOOL_TURNS):
        resp = client.messages.create(
            model=model,
            max_tokens=4000,
            system=system,
            messages=messages,
            tools=tools,
        )
        run.usage.add(resp.usage)
        messages.append({"role": "assistant", "content": resp.content})

        if resp.stop_reason != "tool_use":
            run.text = "".join(
                b.text for b in resp.content if b.type == "text"
            )
            break

        results = []
        for block in resp.content:
            if block.type != "tool_use":
                continue
            impl = tool_impls.get(block.name)
            if impl is None:
                out, is_err = f"No such tool: {block.name}", True
            else:
                try:
                    out, is_err = impl(block.input), False
                except Exception as e:  # never let a tool crash the run
                    out, is_err = f"Tool raised: {e!r}", True

            run.tool_calls.append(
                {"turn": turn, "name": block.name, "input": block.input,
                 "output": out[:1000], "error": is_err}
            )
            results.append({
                "type": "tool_result",
                "tool_use_id": block.id,
                "content": out,
                "is_error": is_err,
            })

        messages.append({"role": "user", "content": results})
    else:
        run.text = "(hit MAX_TOOL_TURNS without finishing)"

    run.transcript = _serializable(messages)
    if log_dir:
        log_dir.mkdir(parents=True, exist_ok=True)
        path = log_dir / f"{role}.json"
        path.write_text(json.dumps({
            "role": role, "model": model, "system": system,
            "transcript": run.transcript, "tool_calls": run.tool_calls,
            "usage": run.usage.__dict__,
        }, indent=2, default=str))

    return run


def call_json(**kwargs) -> dict | list:
    """Same as `call`, but expects and parses a JSON reply."""
    run = call(**kwargs)
    text = run.text.strip()
    if text.startswith("```"):
        text = text.split("```")[1]
        text = text[4:] if text.startswith("json") else text
    return json.loads(text.strip())


def _serializable(messages: list[dict]) -> list[dict]:
    out = []
    for m in messages:
        c = m["content"]
        if isinstance(c, str):
            out.append({"role": m["role"], "content": c})
        else:
            out.append({
                "role": m["role"],
                "content": [
                    b if isinstance(b, dict) else b.model_dump() for b in c
                ],
            })
    return out