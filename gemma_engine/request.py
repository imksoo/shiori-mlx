"""The accepted chat request and the projection of it that reaches the engine."""

from typing import Any, Literal

from fastapi import HTTPException
from pydantic import AliasChoices, BaseModel, Field

from . import MODEL_ID


class Chat(BaseModel):
    model: str = MODEL_ID
    messages: list[dict[str, Any]] = Field(min_length=1, max_length=4096)
    tools: list[dict[str, Any]] | None = None
    tool_choice: Literal["auto", "none"] = "auto"
    n: Literal[1] = 1
    temperature: float = Field(default=1.0, ge=0, le=2)
    top_p: float = Field(default=0.95, gt=0, le=1)
    top_k: int = Field(default=0, ge=0, le=262144)
    min_p: float = Field(default=0, ge=0, le=1)
    presence_penalty: float = Field(default=0, ge=-2, le=2)
    frequency_penalty: float = Field(default=0, ge=-2, le=2)
    repetition_penalty: float = Field(default=1, gt=0, le=3)
    repetition_context_size: int | None = Field(default=None, gt=0, le=8192)
    no_repeat_ngram_size: int = Field(default=0, ge=0, le=64)
    ngram_window: int | None = Field(default=None, gt=0, le=32768)
    max_tokens: int = Field(default=8192, gt=0, le=65536,
                           validation_alias=AliasChoices("max_tokens", "max_completion_tokens"))
    seed: int | None = Field(default=None, ge=0, le=2**32 - 1)
    stop: str | list[str] | None = None
    stream: bool = False
    stream_options: dict[str, bool] | None = None
    chat_template_kwargs: dict[str, Any] | None = None
    enable_thinking: bool | None = None
    response_format: dict[str, Any] | None = None


def controls(body: Chat):
    content = []
    for message in body.messages:
        role, value = message.get("role"), message.get("content")
        if role not in ("system", "developer", "user", "assistant", "tool"):
            raise HTTPException(400, "Unsupported message role.")
        if isinstance(value, list):
            if any(not isinstance(part, dict) or part.get("type") != "text"
                   or not isinstance(part.get("text"), str) for part in value):
                raise HTTPException(400, "This endpoint accepts text only.")
            value = "".join(part["text"] for part in value)
        if not isinstance(value, str) and not (value is None and role == "assistant" and message.get("tool_calls")):
            raise HTTPException(400, "Message content must be text.")
        row = {"role": "system" if role == "developer" else role, "content": value}
        for name in ("tool_calls", "tool_call_id", "name"):
            if name in message:
                row[name] = message[name]
        content.append(row)
    tools = body.tools if body.tool_choice == "auto" else None
    if tools and any(tool.get("type") != "function" or not isinstance(tool.get("function"), dict)
                     or not isinstance(tool["function"].get("name"), str) for tool in tools):
        raise HTTPException(400, "Only function tool definitions are supported.")
    if body.response_format and body.response_format.get("type") != "text":
        raise HTTPException(400, "This endpoint supports text and function calls.")
    stop = [body.stop] if isinstance(body.stop, str) else body.stop
    if stop and (len(stop) > 8 or any(not part or len(part) > 256 for part in stop)):
        raise HTTPException(400, "Invalid stop sequence.")
    opts = body.chat_template_kwargs or {}
    thinking = opts.get("enable_thinking", False) if body.enable_thinking is None else body.enable_thinking
    if thinking is not False:
        raise HTTPException(400, "This writing profile uses direct generation without a separate thinking channel.")
    names = ("temperature", "top_p", "top_k", "min_p", "seed", "max_tokens", "repetition_penalty",
             "presence_penalty", "frequency_penalty", "repetition_context_size", "no_repeat_ngram_size", "ngram_window")
    return content, tools, {**body.model_dump(include=set(names), exclude_none=True),
                            "stop": stop, "chat_template_kwargs": {"enable_thinking": False}}
