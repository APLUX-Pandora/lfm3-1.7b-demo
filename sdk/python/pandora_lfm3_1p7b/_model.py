"""Public LanguageModel, DynamicCache, and streaming API for LFM3-1.7B."""

from __future__ import annotations

import ctypes as C
from dataclasses import dataclass, field
import json
import math
import os
import threading
from types import MappingProxyType
from typing import Any, Iterator, Mapping, Sequence
import weakref

from ._errors import (
    BusyError,
    InvalidInputError,
    StateError,
    UnsupportedFeatureError,
    raise_for_status,
)
from ._native import (
    Lfm3GenerateOptions,
    Lfm3Message,
    Lfm3StreamEvent,
    get_lib,
)
from ._runtime import Runtime

_FINISH_REASONS = {
    0: None,
    1: "stop",
    2: "length",
    3: "cancelled",
    4: "tool_calls",
}


def _flatten_tool_calls(raw_calls: Any) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    if not isinstance(raw_calls, list):
        return out
    for tc in raw_calls:
        if not isinstance(tc, Mapping):
            continue
        fn = tc.get("function")
        if isinstance(fn, Mapping):
            args = fn.get("arguments", "{}")
            if not isinstance(args, str):
                args = json.dumps(args, ensure_ascii=False)
            out.append({
                "id": str(tc.get("id", "")),
                "name": str(fn.get("name", "")),
                "arguments": args,
            })
        else:
            args = tc.get("arguments", "{}")
            if not isinstance(args, str):
                args = json.dumps(args, ensure_ascii=False)
            out.append({
                "id": str(tc.get("id", "")),
                "name": str(tc.get("name", "")),
                "arguments": args,
            })
    return out


def _normalize_messages_for_json(messages: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    if not isinstance(messages, Sequence) or isinstance(messages, (str, bytes)) or len(messages) == 0:
        raise InvalidInputError("messages must be a non-empty sequence of message mappings")
    out: list[dict[str, Any]] = []
    for i, msg in enumerate(messages):
        if not isinstance(msg, Mapping):
            raise InvalidInputError(f"messages[{i}] must be a mapping")
        role = msg.get("role")
        if not isinstance(role, str) or role not in ("system", "user", "assistant", "tool"):
            raise InvalidInputError(f"Unsupported or invalid role at messages[{i}]: {role!r}")
        content = msg.get("content")
        if content is None:
            text = ""
        elif isinstance(content, str):
            text = content
        elif isinstance(content, Sequence) and not isinstance(content, (bytes, bytearray)):
            parts: list[str] = []
            for j, part in enumerate(content):
                if not isinstance(part, Mapping):
                    raise InvalidInputError(f"messages[{i}].content[{j}] must be a mapping")
                ptype = part.get("type")
                if ptype == "text":
                    t = part.get("text")
                    if not isinstance(t, str):
                        raise InvalidInputError(f"messages[{i}].content[{j}].text must be a string")
                    parts.append(t)
                elif ptype in ("image", "audio", "video"):
                    raise UnsupportedFeatureError(
                        f"LFM3-1.7B is a text-only model and does not support {ptype!r} input"
                    )
                else:
                    raise UnsupportedFeatureError(f"Unsupported content part type: {ptype!r}")
            text = "".join(parts)
        else:
            raise InvalidInputError(f"messages[{i}].content must be a string, None, or content-part list")
        item: dict[str, Any] = {"role": role, "content": text}
        if role == "assistant" and msg.get("tool_calls") is not None:
            raw_tcs = msg["tool_calls"]
            if not isinstance(raw_tcs, Sequence) or isinstance(raw_tcs, (str, bytes, bytearray)):
                raise InvalidInputError(f"messages[{i}].tool_calls must be a sequence")
            if raw_tcs:
                item["tool_calls"] = list(raw_tcs)
        if role == "tool":
            if msg.get("tool_call_id") is not None:
                item["tool_call_id"] = str(msg["tool_call_id"])
            if msg.get("name") is not None:
                item["name"] = str(msg["name"])
        out.append(item)
    return out


def _needs_json_path(
    messages: Sequence[Mapping[str, Any]],
    tools: Any,
    tool_choice: Any,
    response_format: Any,
    prefill_error_threshold: Any = None,
) -> bool:
    if not isinstance(messages, Sequence) or isinstance(messages, (str, bytes, bytearray)):
        return False
    if (
        tools is not None
        or tool_choice is not None
        or response_format is not None
        or prefill_error_threshold is not None
    ):
        return True
    for msg in messages:
        if isinstance(msg, Mapping):
            if msg.get("role") == "tool" or msg.get("tool_calls"):
                return True
    return False

_ERR_CAP = 1024
_INT32_MAX = 0x7FFFFFFF
_UINT32_MAX = 0xFFFFFFFF
_SEED_EXPLICIT_BIT = 1 << 63


@dataclass(frozen=True)
class GenerationResult:
    """Final output of a generation request."""

    text: str
    finish_reason: str
    thinking: str = ""
    audio: None = None
    tool_calls: list[dict[str, Any]] = field(default_factory=list)
    statistics: Mapping[str, Any] = field(default_factory=lambda: MappingProxyType({}))


@dataclass(frozen=True)
class StreamUpdate:
    """Incremental update yielded by GenerationStream."""

    delta: str
    text: str
    finish_reason: str | None
    thinking_delta: str = ""
    thinking: str = ""
    audio_delta: None = None
    tool_call_deltas: list[dict[str, Any]] = field(default_factory=list)


class DynamicCache:
    """Reusable multi-turn KV/recurrent cache bound to one LanguageModel and process."""

    def __init__(self) -> None:
        self._handle: C.c_void_p | None = None
        self._owner: LanguageModel | None = None
        self._pid: int = os.getpid()
        self._closed: bool = False

    def _ensure_handle(self, model: LanguageModel) -> C.c_void_p:
        if self._closed:
            raise StateError("DynamicCache is closed")
        if os.getpid() != self._pid:
            raise StateError("DynamicCache cannot be used after fork")
        if self._owner is not None and self._owner is not model:
            raise InvalidInputError("DynamicCache belongs to a different LanguageModel instance")
        if self._handle is None:
            lib = get_lib()
            handle = C.c_void_p()
            err = C.create_string_buffer(_ERR_CAP)
            rc = lib.lfm3_cache_create(model._require_handle(), C.byref(handle), err, _ERR_CAP)
            raise_for_status(rc, err.value.decode("utf-8", errors="replace"))
            self._handle = handle
            self._owner = model
            model._register_cache(self)
        return self._handle

    def query(self) -> Mapping[str, Any]:
        """Inspect turn count, history tokens, capacity, remaining tokens, and validity."""
        if self._closed:
            raise StateError("DynamicCache is closed")
        if os.getpid() != self._pid:
            raise StateError("DynamicCache cannot be used after fork")
        if self._handle is None:
            return MappingProxyType({
                "turns": 0,
                "logical_history_tokens": 0,
                "system_tokens": 0,
                "turn_tokens": [],
                "context_capacity": 0,
                "context_usable_tokens": 0,
                "remaining_tokens": 0,
                "valid": True,
            })
        out = C.create_string_buffer(16384)
        err = C.create_string_buffer(_ERR_CAP)
        rc = get_lib().lfm3_cache_query_json(self._handle, out, len(out), err, _ERR_CAP)
        raise_for_status(rc, err.value.decode("utf-8", errors="replace"))
        return MappingProxyType(json.loads(out.value.decode("utf-8")))

    def reset(self) -> None:
        """Clear all conversation state (including system prompt) without touching the NPU."""
        if self._closed:
            raise StateError("DynamicCache is closed")
        if os.getpid() != self._pid:
            raise StateError("DynamicCache cannot be used after fork")
        if self._handle is None:
            return
        err = C.create_string_buffer(_ERR_CAP)
        rc = get_lib().lfm3_cache_reset(self._handle, err, _ERR_CAP)
        raise_for_status(rc, err.value.decode("utf-8", errors="replace"))

    def rebuild(self, *, system: str | None = None, retain_from_turn: int = 0) -> DynamicCache:
        """Rebuild this cache into a NEW DynamicCache (new system prompt and/or retained tail turns).

        `system=None` uses the model's default system prompt (`""`).
        `system=""` sets an empty system segment.
        `retain_from_turn` is 0-based; passing the current turn count drops all turns.
        """
        if self._closed:
            raise StateError("DynamicCache is closed")
        if self._handle is None or self._owner is None:
            raise InvalidInputError("rebuild requires a bound cache with a completed turn")
        if os.getpid() != self._pid:
            raise StateError("DynamicCache cannot be used after fork")
        if (
            isinstance(retain_from_turn, bool)
            or not isinstance(retain_from_turn, int)
            or retain_from_turn < 0
            or retain_from_turn > _UINT32_MAX
        ):
            raise InvalidInputError("retain_from_turn must be a non-negative 32-bit integer")
        if system is not None and not isinstance(system, str):
            raise InvalidInputError("system must be a string or None")

        sys_bytes = None if system is None else system.encode("utf-8")
        new_handle = C.c_void_p()
        err = C.create_string_buffer(_ERR_CAP)
        rc = get_lib().lfm3_cache_rebuild(
            self._handle, sys_bytes, int(retain_from_turn), C.byref(new_handle), err, _ERR_CAP
        )
        raise_for_status(rc, err.value.decode("utf-8", errors="replace"))
        new_cache = DynamicCache()
        new_cache._handle = new_handle
        new_cache._owner = self._owner
        self._owner._register_cache(new_cache)
        return new_cache

    def save(self, path: str | os.PathLike[str]) -> Mapping[str, Any]:
        """Save the conversation (KV, recurrent state, and history) to a new directory."""
        if self._closed:
            raise StateError("DynamicCache is closed")
        if self._handle is None:
            raise InvalidInputError("Save requires a bound cache with a completed turn")
        if os.getpid() != self._pid:
            raise StateError("DynamicCache cannot be used after fork")
        out = C.create_string_buffer(4096)
        err = C.create_string_buffer(_ERR_CAP)
        rc = get_lib().lfm3_cache_save(
            self._handle, os.fspath(path).encode("utf-8"), out, len(out), err, _ERR_CAP
        )
        raise_for_status(rc, err.value.decode("utf-8", errors="replace"))
        return MappingProxyType(json.loads(out.value.decode("utf-8")))

    @classmethod
    def load(cls, path: str | os.PathLike[str], model: LanguageModel) -> DynamicCache:
        """Restore a saved conversation directory into `model`."""
        if not isinstance(model, LanguageModel):
            raise InvalidInputError("model must be a LanguageModel instance")
        handle = C.c_void_p()
        err = C.create_string_buffer(_ERR_CAP)
        rc = get_lib().lfm3_cache_load(
            model._require_handle(), os.fspath(path).encode("utf-8"), C.byref(handle), err, _ERR_CAP
        )
        raise_for_status(rc, err.value.decode("utf-8", errors="replace"))
        cache = cls()
        cache._handle = handle
        cache._owner = model
        model._register_cache(cache)
        return cache

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        handle = self._handle
        self._handle = None
        if handle is not None and os.getpid() == self._pid:
            get_lib().lfm3_cache_destroy(handle)
        self._owner = None

    def __enter__(self) -> DynamicCache:
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass


def _marshal_messages(messages: Sequence[Mapping[str, Any]]) -> tuple[Any, list[bytes]]:
    if not isinstance(messages, Sequence) or isinstance(messages, (str, bytes)) or len(messages) == 0:
        raise InvalidInputError("messages must be a non-empty sequence of message mappings")

    keepalive: list[bytes] = []
    c_msgs = (Lfm3Message * len(messages))()
    for i, msg in enumerate(messages):
        if not isinstance(msg, Mapping):
            raise InvalidInputError(f"messages[{i}] must be a mapping")
        role = msg.get("role")
        if not isinstance(role, str) or role not in ("system", "user", "assistant"):
            raise InvalidInputError(f"Unsupported or invalid role at messages[{i}]: {role!r}")

        content = msg.get("content")
        if isinstance(content, str):
            text = content
        elif isinstance(content, Sequence) and not isinstance(content, (bytes, bytearray)):
            parts: list[str] = []
            for j, part in enumerate(content):
                if not isinstance(part, Mapping):
                    raise InvalidInputError(f"messages[{i}].content[{j}] must be a mapping")
                ptype = part.get("type")
                if ptype == "text":
                    t = part.get("text")
                    if not isinstance(t, str):
                        raise InvalidInputError(f"messages[{i}].content[{j}].text must be a string")
                    parts.append(t)
                elif ptype in ("image", "audio", "video"):
                    raise UnsupportedFeatureError(
                        f"LFM3-1.7B is a text-only model and does not support {ptype!r} input"
                    )
                else:
                    raise UnsupportedFeatureError(f"Unsupported content part type: {ptype!r}")
            text = "".join(parts)
        else:
            raise InvalidInputError(f"messages[{i}].content must be a string or content-part list")

        role_b = role.encode("utf-8")
        content_b = text.encode("utf-8")
        keepalive.append(role_b)
        keepalive.append(content_b)
        c_msgs[i].role = role_b
        c_msgs[i].content = content_b

    return c_msgs, keepalive


def _build_options(
    model: LanguageModel,
    *,
    max_new_tokens: int | None = None,
    do_sample: bool | None = None,
    temperature: float | None = None,
    top_p: float | None = None,
    top_k: int | None = None,
    repetition_penalty: float | None = None,
    presence_penalty: float | None = None,
    frequency_penalty: float | None = None,
    thinking: bool = False,
    return_audio: bool = False,
    seed: int | None = None,
    past_key_values: DynamicCache | None = None,
) -> Lfm3GenerateOptions:
    if return_audio:
        raise UnsupportedFeatureError("LFM3-1.7B does not support audio output (return_audio=True)")
    if not isinstance(thinking, bool):
        raise InvalidInputError("thinking must be a bool")

    opts = get_lib().lfm3_generate_options_default()
    opts.thinking = 1 if thinking else 0

    if max_new_tokens is not None:
        if isinstance(max_new_tokens, bool) or not isinstance(max_new_tokens, int):
            raise InvalidInputError("max_new_tokens must be an integer")
        if max_new_tokens < 1 or max_new_tokens > _INT32_MAX:
            raise InvalidInputError("max_new_tokens must be a positive 32-bit integer")
        opts.max_new_tokens = max_new_tokens

    if do_sample is not None:
        if not isinstance(do_sample, bool):
            raise InvalidInputError("do_sample must be a bool")
        opts.do_sample = 1 if do_sample else 0

    if temperature is not None:
        if isinstance(temperature, bool) or not isinstance(temperature, (int, float)):
            raise InvalidInputError("temperature must be a number")
        temp_f = float(temperature)
        if not math.isfinite(temp_f) or temp_f <= 0.0:
            raise InvalidInputError("temperature must be a finite number > 0")
        opts.temperature = temp_f

    if top_p is not None:
        if isinstance(top_p, bool) or not isinstance(top_p, (int, float)):
            raise InvalidInputError("top_p must be a number")
        top_p_f = float(top_p)
        if not math.isfinite(top_p_f) or top_p_f <= 0.0 or top_p_f > 1.0:
            raise InvalidInputError("top_p must be a finite number in (0, 1]")
        opts.top_p = top_p_f

    if top_k is not None:
        if isinstance(top_k, bool) or not isinstance(top_k, int):
            raise InvalidInputError("top_k must be an integer")
        if top_k < 1 or top_k > _INT32_MAX:
            raise InvalidInputError("top_k must be an integer >= 1")
        opts.top_k = top_k

    if repetition_penalty is not None:
        if isinstance(repetition_penalty, bool) or not isinstance(repetition_penalty, (int, float)):
            raise InvalidInputError("repetition_penalty must be a number")
        rep_f = float(repetition_penalty)
        if not math.isfinite(rep_f) or rep_f <= 0.0:
            raise InvalidInputError("repetition_penalty must be a finite number > 0")
        opts.repetition_penalty = rep_f

    for name, value in (("presence_penalty", presence_penalty), ("frequency_penalty", frequency_penalty)):
        if value is None:
            continue
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise InvalidInputError(f"{name} must be a number")
        value_f = float(value)
        if not math.isfinite(value_f) or value_f < -2.0 or value_f > 2.0:
            raise InvalidInputError(f"{name} must be a finite number in [-2, 2]")
        setattr(opts, name, value_f)

    if seed is not None:
        if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0 or seed > _INT32_MAX:
            raise InvalidInputError("seed must be a non-negative 32-bit signed integer (0..2147483647)")
        opts.seed = _SEED_EXPLICIT_BIT | seed

    if past_key_values is not None:
        if not isinstance(past_key_values, DynamicCache):
            raise InvalidInputError("past_key_values must be a DynamicCache instance")
        opts.past_key_values = past_key_values._ensure_handle(model)

    return opts


class GenerationStream:
    """Context-managed iterator yielding StreamUpdate chunks and exposing `.result` on completion."""

    def __init__(self, model: LanguageModel, handle: C.c_void_p, *, json_mode: bool = False) -> None:
        self._model = model
        self._handle: C.c_void_p | None = handle
        self._json_mode: bool = json_mode
        self._pid: int = os.getpid()
        self._closed: bool = False
        self._result: GenerationResult | None = None

    def __iter__(self) -> Iterator[StreamUpdate]:
        return self

    def __next__(self) -> StreamUpdate:
        if self._closed or self._handle is None:
            raise StopIteration
        if os.getpid() != self._pid:
            raise StateError("GenerationStream cannot be used after fork")

        err = C.create_string_buffer(_ERR_CAP)
        if self._json_mode:
            ev_ptr = C.c_void_p()
            rc = get_lib().lfm3_stream_next_json(self._handle, C.byref(ev_ptr), err, _ERR_CAP)
            if rc < 0:
                self.close()
                raise_for_status(-rc, err.value.decode("utf-8", errors="replace"))
            if rc == 0:
                self.close()
                raise StopIteration
            try:
                raw_bytes = C.cast(ev_ptr, C.c_char_p).value
                raw_json = raw_bytes.decode("utf-8", errors="replace") if raw_bytes is not None else "{}"
            finally:
                get_lib().lfm3_string_free(ev_ptr)
            payload = json.loads(raw_json)
            delta = str(payload.get("delta") or "")
            text = str(payload.get("text") or "")
            thinking_delta = str(payload.get("thinking_delta") or "")
            thinking = str(payload.get("thinking") or "")
            finish = payload.get("finish_reason")
            tc_deltas = list(payload.get("tool_call_deltas") or [])
            tool_calls = _flatten_tool_calls(payload.get("tool_calls"))
        else:
            ev = Lfm3StreamEvent()
            rc = get_lib().lfm3_stream_next(self._handle, C.byref(ev), err, _ERR_CAP)
            if rc < 0:
                self.close()
                raise_for_status(-rc, err.value.decode("utf-8", errors="replace"))
            if rc == 0:
                self.close()
                raise StopIteration
            delta = ev.delta.decode("utf-8", errors="replace") if ev.delta else ""
            text = ev.text.decode("utf-8", errors="replace") if ev.text else ""
            thinking_delta = ev.thinking_delta.decode("utf-8", errors="replace") if ev.thinking_delta else ""
            thinking = ev.thinking.decode("utf-8", errors="replace") if ev.thinking else ""
            finish = _FINISH_REASONS.get(ev.finish_reason)
            tc_deltas = []
            tool_calls = []

        if finish is not None:
            stats_buf = C.create_string_buffer(4096)
            stats: Mapping[str, Any]
            if get_lib().lfm3_stream_statistics_json(self._handle, stats_buf, len(stats_buf)) == 0:
                stats = MappingProxyType(json.loads(stats_buf.value.decode("utf-8")))
            else:
                stats = self._model._read_last_statistics()
            self._result = GenerationResult(
                text=text,
                finish_reason=finish,
                thinking=thinking,
                audio=None,
                tool_calls=tool_calls,
                statistics=stats,
            )
            self.close()

        return StreamUpdate(
            delta=delta,
            text=text,
            finish_reason=finish,
            thinking_delta=thinking_delta,
            thinking=thinking,
            audio_delta=None,
            tool_call_deltas=tc_deltas,
        )

    @property
    def result(self) -> GenerationResult:
        if self._result is None:
            raise StateError("Stream has not finished yet; consume the stream first")
        return self._result

    def cancel(self) -> None:
        if self._handle is not None and not self._closed and os.getpid() == self._pid:
            get_lib().lfm3_stream_cancel(self._handle)

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        handle = self._handle
        self._handle = None
        if handle is not None and os.getpid() == self._pid:
            get_lib().lfm3_stream_destroy(handle)

    def __enter__(self) -> GenerationStream:
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass


class LanguageModel:
    """LFM3-1.7B text language model running on Qualcomm NPU (PNPU backend)."""

    def __init__(self, handle: C.c_void_p, runtime: Runtime | None) -> None:
        self._handle: C.c_void_p | None = handle
        self._external_runtime = runtime
        self._pid: int = os.getpid()
        self._closed: bool = False
        self._lock = threading.Lock()
        self._caches: weakref.WeakSet[DynamicCache] = weakref.WeakSet()
        self._streams: weakref.WeakSet[GenerationStream] = weakref.WeakSet()

        buf = C.create_string_buffer(4096)
        rc = get_lib().lfm3_model_capabilities_json(handle, buf, len(buf))
        raise_for_status(rc, "Failed to read model capabilities")
        raw_caps = json.loads(buf.value.decode("utf-8"))
        # Freeze nested sequences to tuples for read-only safety.
        frozen = {
            k: (tuple(v) if isinstance(v, list) else v)
            for k, v in raw_caps.items()
        }
        self._capabilities: Mapping[str, Any] = MappingProxyType(frozen)
        self._backend: str = str(self._capabilities.get("backend", "pnpu"))

    @classmethod
    def from_pretrained(
        cls,
        model_file: str | os.PathLike[str],
        *,
        context_length: int | str = "auto",
        kv_cache_type: str = "auto",
        runtime: Runtime | None = None,
        max_concurrency: int = 1,
        async_init: bool = True,
        load_threads: int = 3,
    ) -> LanguageModel:
        if runtime is not None and not isinstance(runtime, Runtime):
            raise InvalidInputError("runtime must be a Runtime instance or None")
        if runtime is not None and getattr(runtime, "_backend_kind", None) == "qnn":
            raise UnsupportedFeatureError("QnnOptions is not supported by this PNPU SDK; use PnpuOptions or omit it")
        if (
            isinstance(max_concurrency, bool)
            or not isinstance(max_concurrency, int)
            or max_concurrency < 1
            or max_concurrency > _INT32_MAX
        ):
            raise InvalidInputError("max_concurrency must be a positive integer")
        if not isinstance(async_init, bool):
            raise InvalidInputError("async_init must be a bool")
        if (
            isinstance(load_threads, bool)
            or not isinstance(load_threads, int)
            or load_threads < 1
            or load_threads > 16
        ):
            raise InvalidInputError("load_threads must be an integer in 1..16")
        if isinstance(context_length, str):
            if context_length != "auto":
                raise InvalidInputError("context_length must be 'auto' or an integer >= 512")
        elif (
            isinstance(context_length, bool)
            or not isinstance(context_length, int)
            or context_length < 512
            or context_length > 131072
        ):
            raise InvalidInputError("context_length must be 'auto' or an integer in 512..131072")
        if not isinstance(kv_cache_type, str) or kv_cache_type not in ("auto", "q8_0", "f16"):
            raise InvalidInputError("kv_cache_type must be 'auto', 'q8_0', or 'f16'")
        if model_file is None:
            raise InvalidInputError("model_file must be a non-empty path to an encrypted .pnpu model file")
        try:
            mf = os.fspath(model_file)
        except TypeError as exc:
            raise InvalidInputError("model_file must be a path string or PathLike") from exc
        if not isinstance(mf, str) or not mf:
            raise InvalidInputError("model_file must be a non-empty path to an encrypted .pnpu model file")

        opts_payload: dict[str, Any] = {
            "model_file": mf,
            "max_concurrency": max_concurrency,
            "async_init": async_init,
            "load_threads": load_threads,
            "context_length": context_length,
            "kv_cache_type": kv_cache_type,
        }
        dir_bytes = b""

        rt_handle = runtime._native_handle() if runtime is not None else C.c_void_p(0)
        handle = C.c_void_p()
        err = C.create_string_buffer(_ERR_CAP)
        opts_json = json.dumps(opts_payload).encode("utf-8")
        rc = get_lib().lfm3_model_open_json(
            dir_bytes,
            rt_handle,
            opts_json,
            C.byref(handle),
            err,
            _ERR_CAP,
        )
        raise_for_status(rc, err.value.decode("utf-8", errors="replace"))
        return cls(handle, runtime)

    def _require_handle(self) -> C.c_void_p:
        if self._closed or self._handle is None:
            raise StateError("LanguageModel is closed")
        if os.getpid() != self._pid:
            raise StateError("LanguageModel cannot be used after fork")
        return self._handle

    def _register_cache(self, cache: DynamicCache) -> None:
        with self._lock:
            self._caches.add(cache)

    def _read_last_statistics(self) -> Mapping[str, Any]:
        if self._closed or self._handle is None:
            return MappingProxyType({})
        buf = C.create_string_buffer(4096)
        rc = get_lib().lfm3_model_last_statistics_json(self._handle, buf, len(buf))
        if rc != 0:
            return MappingProxyType({})
        return MappingProxyType(json.loads(buf.value.decode("utf-8")))

    @property
    def capabilities(self) -> Mapping[str, Any]:
        return self._capabilities

    @property
    def max_concurrency(self) -> int:
        return int(self._capabilities.get("max_concurrency", 1))

    def count_tokens(
        self,
        messages: Sequence[Mapping[str, Any]],
        *,
        thinking: bool = False,
        return_audio: bool = False,
        past_key_values: DynamicCache | None = None,
        max_new_tokens: int | None = None,
        tools: Sequence[Mapping[str, Any]] | None = None,
        tool_choice: str | Mapping[str, Any] | None = None,
        parallel_tool_calls: bool = True,
    ) -> Mapping[str, Any]:
        """Count prompt tokens and context fit using the exact same template without running inference."""
        handle = self._require_handle()
        if return_audio:
            raise UnsupportedFeatureError("LFM3-1.7B does not support audio output (return_audio=True)")
        if not isinstance(thinking, bool):
            raise InvalidInputError("thinking must be a bool")
        if not isinstance(parallel_tool_calls, bool):
            raise InvalidInputError("parallel_tool_calls must be a bool")
        if max_new_tokens is not None and (
            isinstance(max_new_tokens, bool)
            or not isinstance(max_new_tokens, int)
            or max_new_tokens < 0
            or max_new_tokens > _INT32_MAX
        ):
            raise InvalidInputError("max_new_tokens must be a non-negative 32-bit integer or None")

        cache_handle = C.c_void_p(0)
        if past_key_values is not None:
            if not isinstance(past_key_values, DynamicCache):
                raise InvalidInputError("past_key_values must be a DynamicCache instance")
            cache_handle = past_key_values._ensure_handle(self)

        out = C.create_string_buffer(4096)
        err = C.create_string_buffer(_ERR_CAP)
        if _needs_json_path(messages, tools, tool_choice, None):
            req_payload: dict[str, Any] = {
                "messages": _normalize_messages_for_json(messages),
                "thinking": thinking,
                "parallel_tool_calls": parallel_tool_calls,
            }
            if max_new_tokens is not None:
                req_payload["max_new_tokens"] = max_new_tokens
            if tools is not None:
                if not isinstance(tools, Sequence) or isinstance(tools, (str, bytes, bytearray)):
                    raise InvalidInputError("tools must be a sequence of tool definitions")
                req_payload["tools"] = list(tools)
            if tool_choice is not None:
                req_payload["tool_choice"] = tool_choice
            try:
                req_bytes = json.dumps(req_payload, ensure_ascii=False).encode("utf-8")
            except (TypeError, ValueError) as exc:
                raise InvalidInputError(f"Request parameters must be JSON-serializable: {exc}") from exc
            rc = get_lib().lfm3_count_tokens_request_json(
                handle,
                req_bytes,
                cache_handle,
                out,
                len(out),
                err,
                _ERR_CAP,
            )
            raise_for_status(rc, err.value.decode("utf-8", errors="replace"))
            return MappingProxyType(json.loads(out.value.decode("utf-8")))

        c_msgs, _keepalive = _marshal_messages(messages)
        opts = get_lib().lfm3_generate_options_default()
        opts.thinking = 1 if thinking else 0
        opts.max_new_tokens = -1 if max_new_tokens is None else max_new_tokens
        if past_key_values is not None:
            opts.past_key_values = cache_handle

        rc = get_lib().lfm3_count_tokens_json(
            handle, c_msgs, len(messages), C.byref(opts), out, len(out), err, _ERR_CAP
        )
        raise_for_status(rc, err.value.decode("utf-8", errors="replace"))
        return MappingProxyType(json.loads(out.value.decode("utf-8")))

    def generate_stream(
        self,
        messages: Sequence[Mapping[str, Any]],
        *,
        max_new_tokens: int | None = None,
        do_sample: bool | None = None,
        temperature: float | None = None,
        top_p: float | None = None,
        top_k: int | None = None,
        repetition_penalty: float | None = None,
        presence_penalty: float | None = None,
        frequency_penalty: float | None = None,
        thinking: bool = False,
        return_audio: bool = False,
        seed: int | None = None,
        past_key_values: DynamicCache | None = None,
        tools: Sequence[Mapping[str, Any]] | None = None,
        tool_choice: str | Mapping[str, Any] | None = None,
        parallel_tool_calls: bool = True,
        response_format: Mapping[str, Any] | None = None,
        prefill_error_threshold: int | None = None,
    ) -> GenerationStream:
        handle = self._require_handle()
        if not isinstance(parallel_tool_calls, bool):
            raise InvalidInputError("parallel_tool_calls must be a bool")
        if prefill_error_threshold is not None:
            if (
                isinstance(prefill_error_threshold, bool)
                or not isinstance(prefill_error_threshold, int)
                or prefill_error_threshold < 0
                or prefill_error_threshold > 99
            ):
                raise InvalidInputError("prefill_error_threshold must be an integer in 0..99")


        # Validate common sampling / cache options identically on both paths.
        opts = _build_options(
            self,
            max_new_tokens=max_new_tokens,
            do_sample=do_sample,
            temperature=temperature,
            top_p=top_p,
            top_k=top_k,
            repetition_penalty=repetition_penalty,
            presence_penalty=presence_penalty,
            frequency_penalty=frequency_penalty,
            thinking=thinking,
            return_audio=return_audio,
            seed=seed,
            past_key_values=past_key_values,
        )
        stream_handle = C.c_void_p()
        err = C.create_string_buffer(_ERR_CAP)
        if _needs_json_path(messages, tools, tool_choice, response_format, prefill_error_threshold):
            req_payload: dict[str, Any] = {
                "messages": _normalize_messages_for_json(messages),
                "thinking": thinking,
                "parallel_tool_calls": parallel_tool_calls,
            }
            if max_new_tokens is not None:
                req_payload["max_new_tokens"] = max_new_tokens
            if do_sample is not None:
                req_payload["do_sample"] = do_sample
            if temperature is not None:
                req_payload["temperature"] = float(temperature)
            if top_p is not None:
                req_payload["top_p"] = float(top_p)
            if top_k is not None:
                req_payload["top_k"] = top_k
            if repetition_penalty is not None:
                req_payload["repetition_penalty"] = float(repetition_penalty)
            if presence_penalty is not None:
                req_payload["presence_penalty"] = float(presence_penalty)
            if frequency_penalty is not None:
                req_payload["frequency_penalty"] = float(frequency_penalty)
            if seed is not None:
                req_payload["seed"] = seed
            if tools is not None:
                if not isinstance(tools, Sequence) or isinstance(tools, (str, bytes, bytearray)):
                    raise InvalidInputError("tools must be a sequence of tool definitions")
                req_payload["tools"] = list(tools)
            if tool_choice is not None:
                req_payload["tool_choice"] = tool_choice
            if response_format is not None:
                if not isinstance(response_format, Mapping):
                    raise InvalidInputError("response_format must be a mapping")
                req_payload["response_format"] = dict(response_format)
            if prefill_error_threshold is not None:
                req_payload["prefill_error_threshold"] = prefill_error_threshold
            try:
                req_bytes = json.dumps(req_payload, ensure_ascii=False).encode("utf-8")
            except (TypeError, ValueError) as exc:
                raise InvalidInputError(f"Request parameters must be JSON-serializable: {exc}") from exc
            cache_handle = opts.past_key_values if past_key_values is not None else C.c_void_p(0)
            rc = get_lib().lfm3_stream_create_json(
                handle,
                req_bytes,
                cache_handle,
                C.byref(stream_handle),
                err,
                _ERR_CAP,
            )
            raise_for_status(rc, err.value.decode("utf-8", errors="replace"))
            stream = GenerationStream(self, stream_handle, json_mode=True)
        else:
            c_msgs, _keepalive = _marshal_messages(messages)
            rc = get_lib().lfm3_stream_create(
                handle, c_msgs, len(messages), C.byref(opts), C.byref(stream_handle), err, _ERR_CAP
            )
            raise_for_status(rc, err.value.decode("utf-8", errors="replace"))
            stream = GenerationStream(self, stream_handle, json_mode=False)
        with self._lock:
            self._streams.add(stream)
        return stream

    def generate(
        self,
        messages: Sequence[Mapping[str, Any]],
        *,
        max_new_tokens: int | None = None,
        do_sample: bool | None = None,
        temperature: float | None = None,
        top_p: float | None = None,
        top_k: int | None = None,
        repetition_penalty: float | None = None,
        presence_penalty: float | None = None,
        frequency_penalty: float | None = None,
        thinking: bool = False,
        return_audio: bool = False,
        seed: int | None = None,
        past_key_values: DynamicCache | None = None,
        tools: Sequence[Mapping[str, Any]] | None = None,
        tool_choice: str | Mapping[str, Any] | None = None,
        parallel_tool_calls: bool = True,
        response_format: Mapping[str, Any] | None = None,
        prefill_error_threshold: int | None = None,
    ) -> GenerationResult:
        with self.generate_stream(
            messages,
            max_new_tokens=max_new_tokens,
            do_sample=do_sample,
            temperature=temperature,
            top_p=top_p,
            top_k=top_k,
            repetition_penalty=repetition_penalty,
            presence_penalty=presence_penalty,
            frequency_penalty=frequency_penalty,
            thinking=thinking,
            return_audio=return_audio,
            seed=seed,
            past_key_values=past_key_values,
            tools=tools,
            tool_choice=tool_choice,
            parallel_tool_calls=parallel_tool_calls,
            response_format=response_format,
            prefill_error_threshold=prefill_error_threshold,
        ) as stream:
            for _ in stream:
                pass
            return stream.result

    def close(self) -> None:
        if self._closed:
            return
        with self._lock:
            active_streams = [s for s in self._streams if not s._closed]
            caches = list(self._caches)
        if active_streams:
            raise BusyError("Cannot close LanguageModel while a GenerationStream is still active")
        self._closed = True
        for cache in caches:
            cache.close()
        handle = self._handle
        self._handle = None
        if handle is not None and os.getpid() == self._pid:
            get_lib().lfm3_model_destroy(handle)
        self._external_runtime = None

    def __enter__(self) -> LanguageModel:
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass
