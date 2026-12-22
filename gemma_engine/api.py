"""Loopback OpenAI-compatible text service for long fiction work."""

import asyncio
from contextlib import AsyncExitStack, aclosing, asynccontextmanager
from hmac import compare_digest
import json
import re
import time
from typing import Any, Literal
import uuid

from fastapi import FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse, StreamingResponse
from pydantic import AliasChoices, BaseModel, Field
from anyio import CancelScope

from . import MODEL_ID
from .empty_think import EmptyThinkFilter
from .history import normalize_history
from .tool_audit import collect, history_counts
from .repeat_audit import repeat_counts
from .envelope_audit import envelope_counts
from .passage_audit import passage_counts
from .runtime import Busy, ContextLimit
from .pressure import MemoryStop
from .validate_calls import CallTrace, OutputRejected, native_candidates, validate_calls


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


def usage(item):
    return {"prompt_tokens": item.prompt_tokens, "completion_tokens": item.completion_tokens,
            "total_tokens": item.prompt_tokens + item.completion_tokens,
            "prompt_tokens_details": {"cached_tokens": item.cached_tokens}}


def _text_diagnostics(item, audit):
    # Only the already-finalized reply, never messages, returned data or engine state.
    stamp = time.perf_counter()
    raw = item.text or ""
    audit["gen_end_length"] = int(item.finish_reason == "length")
    audit["gen_end_stop"] = int(item.finish_reason == "stop")
    native = item.tool_calls or ()
    audit["gen_native_calls"] = len(native)
    try:
        audit.update(envelope_counts(raw))
    except Exception:
        audit["env_error"] = 1
    try:
        # A native parser may expose the generated text only inside arguments.
        # Analyze at most one extra source, ignoring IDs, tool names and paths.
        source = raw
        for call in native[:16]:
            if not isinstance(call, dict):
                continue
            fn = call.get('function', call)
            args = fn.get('arguments') if isinstance(fn, dict) else None
            if isinstance(args, dict):
                args = args.get('content')
            if isinstance(args, str) and len(args) > len(source):
                source = args
        audit["para_native"] = int(source is not raw)
        audit.update(passage_counts(source))
    except Exception:
        audit["para_error"] = 1
    audit["text_scan_us"] = int(1e6*(time.perf_counter()-stamp))


def parsed(item, runtime, tools, audit=None, history=()):
    if audit is not None:
        audit["tool_definitions"] = len(tools or ())
        audit["tool_parse_completed"] = 0
        try:
            _text_diagnostics(item, audit)
        except Exception:
            audit["text_scan_error"] = 1
    errors = []
    if not tools:
        if item.finish_reason == "tool_calls" or getattr(item, "tool_calls", None):
            raise OutputRejected()
        return item.text, [], item.finish_reason
    from omlx.api.parser_tool_calls import convert_parser_tool_calls
    from omlx.api.tool_calling import parse_tool_calls

    source = item.text or ""
    marker = None
    if getattr(item, "tool_calls", None):
        text, calls = item.text, convert_parser_tool_calls(native_candidates(item.tool_calls))
    else:
        # The generic parser drops even NONEMPTY thought blocks before parsing.
        # Shield literal opening tags and restore them before filtering visible text.
        raw = item.text or ""
        marker = uuid.uuid4().hex if "<think>" in raw else None
        # Also shield markup within complete blocks so it cannot become a call.
        source = (re.sub(r"<think>.*?</think>", lambda m: m[0].replace("<", marker),
                         raw, flags=re.DOTALL) if marker else raw)
        text, calls = parse_tool_calls(source, runtime.backend.tokenizer, tools, parse_errors=errors)
        if marker:
            text = (text or "").replace(marker, "<")
            for call in calls or ():
                call.function.arguments = call.function.arguments.replace(marker, "<")
    allowed = {tool["function"]["name"] for tool in tools}
    verified = [entry.model_dump() for entry in calls or () if entry.function.name in allowed]
    if audit is not None:
        audit["tool_parse_completed"] = 1
        try:
            audit.update(collect(tools, item, len(calls or ()), verified, errors))
        except Exception:
            audit["tool_audit_error"] = 1
        try:
            audit.update(repeat_counts(history, verified))
        except Exception:
            audit["tool_comparison_unavailable"] = 1
    validate_calls(item, tools, source, len(calls or ()), verified, errors, marker)
    return text, verified, ("tool_calls" if verified else item.finish_reason)


def _deliver(item, runtime, tools, admitted, history, trace):
    if (getattr(item, "finished", None) is not True
            or getattr(item, "finish_reason", None) not in ("stop", "length", "tool_calls")):
        raise OutputRejected("incomplete_generation")
    text, calls, reason = parsed(item, runtime, tools, admitted.tool_counts, history)
    # A missing final call can otherwise look like a successful empty reply.
    # Check both directions even when the final parser returns zero entries.
    if trace is not None and not trace.matches(item.text or ""):
        # A quoted example may consist solely of a literal opening marker.
        # The parser already excludes complete thought blocks. Only accept
        # such a non-call when the entire raw suffix survived unchanged.
        suffix = "".join(trace.parts).rstrip() if not calls else ""
        if not (suffix and "<think>" in (text or "") and text.endswith(suffix)):
            admitted.tool_counts["tool_delta_mismatch"] = 1
            raise OutputRejected()
    visible = admitted.output_filter = EmptyThinkFilter()
    return visible.feed(text or "") + visible.finish(), calls, reason


def _rejected(admitted):
    counts = admitted.tool_counts
    counts.update(response_verified=0, transport_sent=0, finish_ok=0, finish_length=0,
                  response_rejected=1, tool_calls_rejected=counts.get("tool_calls_returned", 0),
                  tool_calls_returned=0, tool_mutations_returned=0)
    if admitted.metrics is not None:
        admitted.metrics["completed"] = False


def sse(payload):
    return "data: " + json.dumps(payload, ensure_ascii=False, allow_nan=False) + "\n\n"


def _verified(admitted, reason):
    admitted.tool_counts.update(response_verified=1, finish_ok=int(reason in ("stop", "tool_calls")),
                                finish_length=int(reason == "length"))


class _Delivery:
    """Finalize the admission only after ASGI has accepted the complete body.

    A successful send is not an acknowledgment of client receipt or of tool
    execution. Never reuse state from a cancelled stream on the next request.
    """
    def __init__(self, *args, admitted, stack, **kwargs):
        super().__init__(*args, **kwargs)
        self._admitted = admitted
        self._stack = stack

    async def __call__(self, scope, receive, send):
        ended = disconnected = False
        admission = self._admitted
        counts = admission.tool_counts

        async def watched_receive():
            nonlocal disconnected
            message = await receive()
            if message["type"] == "http.disconnect" and not ended:
                disconnected = True
            return message

        async def watched_send(message):
            nonlocal ended
            await send(message)
            if message["type"] == "http.response.body" and not message.get("more_body", False):
                ended = True

        try:
            await super().__call__(scope, watched_receive, watched_send)
            if ended and not disconnected and counts.get("response_verified"):
                counts["transport_sent"] = 1
        finally:
            with CancelScope(shield=True):
                try:
                    # Starlette may cancel a send while the generator is suspended
                    # at yield, or never enter it if the headers cannot be sent.
                    iterator = getattr(self, "body_iterator", None)
                    if iterator is not None:
                        await iterator.aclose()
                finally:
                    if not counts.get("transport_sent") and not counts.get("response_rejected"):
                        counts["transport_interrupted"] = 1
                        _rejected(admission)
                    await self._stack.aclose()


class _DeliveredStream(_Delivery, StreamingResponse):
    pass


class _DeliveredJSON(_Delivery, JSONResponse):
    pass


class ApiKeyAuth:
    def __init__(self, app, key):
        self.app = app
        self.key = key

    async def __call__(self, scope, receive, send):
        if scope["type"] == "http":
            headers = dict(scope["headers"])
            credentials = headers.get(b"authorization", b"")
            scheme, _, bearer = credentials.partition(b" ")
            supplied = bearer.strip() if scheme.lower() == b"bearer" else headers.get(b"x-api-key", b"").strip()
            if not compare_digest(supplied, self.key):
                response = JSONResponse({"error": {"message": "A valid API key is required."}}, status_code=401,
                                        headers={"WWW-Authenticate": "Bearer"})
                await response(scope, receive, send)
                return
        await self.app(scope, receive, send)


def memory_error():
    return JSONResponse({"error": {"message": "Memory limit reached. Reduce the input before retrying.",
        "type": "invalid_request_error", "code": "memory_limit_exceeded"}}, status_code=400)


def create_app(runtime, api_key):
    @asynccontextmanager
    async def lifespan(app):
        stop = asyncio.Event()
        watcher = asyncio.create_task(runtime.watch_idle(stop))
        try:
            yield
        finally:
            stop.set()
            await watcher
            await runtime.close()

    app = FastAPI(title="Gemma 4 Mac", lifespan=lifespan, docs_url=None, redoc_url=None)

    app.add_middleware(ApiKeyAuth, key=api_key)

    @app.exception_handler(RequestValidationError)
    async def invalid(request, error):
        return JSONResponse({"error": {"message": "Invalid text completion parameters.",
                                      "type": "invalid_request_error"}}, status_code=422)

    @app.get("/health")
    async def health():
        return runtime.status()

    @app.get("/v1/models")
    async def models():
        return {"object": "list", "data": [{"id": name, "object": "model", "owned_by": "local"}
                                         for name in ("gemma4", MODEL_ID)]}

    @app.post("/v1/chat/completions")
    async def complete(body: Chat, request: Request):
        if body.model not in (MODEL_ID, "gemma4"):
            raise HTTPException(404, "The requested model is unavailable.")
        messages, tools, settings = controls(body)
        history_metrics = normalize_history(messages)
        try:
            history_metrics.update(history_counts(messages))
        except Exception:
            history_metrics["history_audit_error"] = 1
        settings["skip_cache_store"] = request.headers.get("X-oMLX-Cache-Store", "").lower() == "off"
        stack = AsyncExitStack()
        try:
            admitted = await stack.enter_async_context(runtime.admit())
            admitted.tool_counts.update(response_verified=0, transport_sent=0, finish_ok=0, finish_length=0)
            if await request.is_disconnected():
                raise HTTPException(499, "The request was cancelled.")
            loaded_for_request = await runtime.load()
            prompt_metrics = await runtime.preflight(messages, tools, settings,
                                                     input_roles=[message["role"] for message in body.messages],
                                                     **({"received": body} if hasattr(runtime, "diag_history") else {}))
        except BaseException as error:
            await stack.aclose()
            if isinstance(error, Busy):
                raise HTTPException(429, str(error)) from None
            if isinstance(error, ContextLimit):
                return JSONResponse({"error": {"message": "Maximum context length exceeded. Shorten the input.",
                    "type": "invalid_request_error", "code": "context_length_exceeded"}}, status_code=400)
            if isinstance(error, MemoryStop) or type(error).__name__ == "PrefillMemoryExceededError":
                return memory_error()
            if type(error).__name__ == "InvalidRequestError":
                raise HTTPException(400, "The request exceeds the input or memory budget.") from None
            if isinstance(error, HTTPException) or not isinstance(error, Exception):
                raise
            runtime.last_error = {"stage": "prepare", "kind": type(error).__name__}
            raise HTTPException(503, "The local inference engine could not prepare the request.") from None

        ident = {"id": "chatcmpl-" + uuid.uuid4().hex, "model": MODEL_ID, "created": int(time.time())}
        think_filter = EmptyThinkFilter()
        prompt_metrics.update(history_metrics)
        prompt_metrics["client_stream"] = int(body.stream)
        admitted.output_filter = think_filter
        trace = CallTrace() if tools else None
        steps = runtime.steps(messages, tools, settings, admitted, prompt_metrics,
                              loaded_for_request=bool(loaded_for_request))
        if body.stream:
            async def stream():
                def chunk(delta, reason=None):
                    return sse({**ident, "object": "chat.completion.chunk",
                                "choices": [{"index": 0, "delta": delta, "finish_reason": reason}]})

                final = None
                try:
                    if tools:
                        from omlx.api.tool_calling import ToolCallStreamFilter

                        filter_tool = ToolCallStreamFilter(runtime.backend.tokenizer, tools=tools)
                    else:
                        filter_tool = None
                    yield chunk({"role": "assistant"})
                    sent = []
                    pending_space = ""
                    before_text = True
                    async with aclosing(steps):
                        async for item in steps:
                            if await request.is_disconnected():
                                return
                            if final is not None and final.finished:
                                raise OutputRejected("incomplete_generation")
                            final = item
                            raw = item.new_text or ""
                            # Validate the whole action batch before exposing it.
                            if (trace and trace.feed(raw)) or item.finished:
                                continue
                            if before_text:
                                raw = raw.lstrip()
                                before_text = not raw
                            delta = filter_tool.feed(raw) if filter_tool else raw
                            delta = pending_space + think_filter.feed(delta or "")
                            visible = delta.rstrip()
                            pending_space = delta[len(visible):]
                            if visible:
                                sent.append(visible)
                                yield chunk({"content": visible})
                    text, calls, reason = _deliver(final, runtime, tools, admitted, messages, trace)
                    prefix = "".join(sent)
                    if not text.startswith(prefix):
                        raise OutputRejected("inconsistent_stream")
                    _verified(admitted, reason)
                    if len(text) > len(prefix):
                        yield chunk({"content": text[len(prefix):]})
                    if calls:
                        yield chunk({"tool_calls": [{"index": i, **call} for i, call in enumerate(calls)]})
                    yield chunk({}, reason)
                    if (body.stream_options or {}).get("include_usage"):
                        yield sse({**ident, "object": "chat.completion.chunk", "choices": [], "usage": usage(final)})
                    yield "data: [DONE]\n\n"
                except OutputRejected as error:
                    _rejected(admitted)
                    yield sse(error.response())
                    yield "data: [DONE]\n\n"
                except MemoryStop:
                    _rejected(admitted)
                    yield sse({"error": {"message": "Memory limit reached.", "code": "memory_limit_exceeded"}})
                    yield "data: [DONE]\n\n"
                except Exception as error:
                    _rejected(admitted)
                    runtime.last_error = {"stage": "generate", "kind": type(error).__name__}
                    yield sse({"error": {"message": "Local generation failed."}})
                    yield "data: [DONE]\n\n"
            return _DeliveredStream(stream(), media_type="text/event-stream",
                                    headers={"Cache-Control": "no-store", "X-Accel-Buffering": "no"},
                                    admitted=admitted, stack=stack)

        handed_off = False
        try:
            final = None
            async with aclosing(steps):
                async for item in steps:
                    if await request.is_disconnected():
                        raise HTTPException(499, "The request was cancelled.")
                    if final is not None and final.finished:
                        raise OutputRejected("incomplete_generation")
                    final = item
                    if trace:
                        trace.feed(item.new_text or "")
            text, calls, reason = _deliver(final, runtime, tools, admitted, messages, trace)
            message = {"role": "assistant", "content": text or (None if calls else "")}
            if calls:
                message["tool_calls"] = calls
            response = _DeliveredJSON(
                {**ident, "object": "chat.completion", "usage": usage(final),
                 "choices": [{"index": 0, "message": message, "finish_reason": reason}]},
                admitted=admitted, stack=stack)
            _verified(admitted, reason)
            handed_off = True
            return response
        except OutputRejected as error:
            _rejected(admitted)
            return JSONResponse(error.response(), status_code=502)
        except MemoryStop:
            _rejected(admitted)
            return memory_error()
        except HTTPException:
            _rejected(admitted)
            raise
        except Exception as error:
            _rejected(admitted)
            runtime.last_error = {"stage": "generate", "kind": type(error).__name__}
            raise HTTPException(503, "Local generation failed.") from None
        finally:
            if not handed_off:
                with CancelScope(shield=True):
                    await stack.aclose()

    return app
