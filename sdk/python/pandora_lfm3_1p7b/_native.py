"""ctypes bindings for libpandora_lfm3_1p7b.so."""

from __future__ import annotations

import ctypes as C
from pathlib import Path
import threading

_LIB: C.CDLL | None = None
_RUNTIME_LIB: C.CDLL | None = None
_LIB_LOCK = threading.Lock()


class Lfm3Message(C.Structure):
    _fields_ = [
        ("role", C.c_char_p),
        ("content", C.c_char_p),
    ]


class Lfm3GenerateOptions(C.Structure):
    _fields_ = [
        ("max_new_tokens", C.c_int32),
        ("do_sample", C.c_int32),
        ("temperature", C.c_float),
        ("top_p", C.c_float),
        ("top_k", C.c_int32),
        ("repetition_penalty", C.c_float),
        ("thinking", C.c_int32),
        ("seed", C.c_uint64),
        ("past_key_values", C.c_void_p),
        ("presence_penalty", C.c_float),
        ("frequency_penalty", C.c_float),
    ]


class Lfm3StreamEvent(C.Structure):
    _fields_ = [
        ("delta", C.c_char_p),
        ("text", C.c_char_p),
        ("thinking_delta", C.c_char_p),
        ("thinking", C.c_char_p),
        ("finish_reason", C.c_int32),
    ]


def _locate_library() -> Path:
    here = Path(__file__).resolve().parent
    candidates = [
        here / "_lib" / "libpandora_lfm3_1p7b.so",
        here.parents[1] / "lib" / "libpandora_lfm3_1p7b.so",
    ]
    for p in candidates:
        if p.is_file():
            return p
    raise FileNotFoundError(
        "Could not locate libpandora_lfm3_1p7b.so in package _lib or sdk/lib"
    )


def get_lib() -> C.CDLL:
    global _LIB, _RUNTIME_LIB
    if _LIB is not None:
        return _LIB
    with _LIB_LOCK:
        if _LIB is not None:
            return _LIB
        # Ensure libpandora_runtime.so.5 from the official pandora-runtime wheel is loaded globally.
        import pandora_runtime
        rt_so = Path(pandora_runtime.__file__).resolve().parent / "libpandora_runtime.so.5"
        if not rt_so.is_file():
            raise FileNotFoundError(f"Missing shared runtime library: {rt_so}")
        _RUNTIME_LIB = C.CDLL(str(rt_so), mode=C.RTLD_GLOBAL)

        lib = C.CDLL(str(_locate_library()))
        lib.lfm3_sdk_version.argtypes = []
        lib.lfm3_sdk_version.restype = C.c_char_p

        lib.lfm3_generate_options_default.argtypes = []
        lib.lfm3_generate_options_default.restype = Lfm3GenerateOptions

        lib.lfm3_model_open_ex.argtypes = [
            C.c_char_p, C.c_void_p, C.c_uint32, C.POINTER(C.c_void_p), C.c_char_p, C.c_size_t,
        ]
        lib.lfm3_model_open_ex.restype = C.c_int32

        lib.lfm3_model_open_json.argtypes = [
            C.c_char_p, C.c_void_p, C.c_char_p, C.POINTER(C.c_void_p), C.c_char_p, C.c_size_t,
        ]
        lib.lfm3_model_open_json.restype = C.c_int32

        lib.lfm3_model_destroy.argtypes = [C.c_void_p]
        lib.lfm3_model_destroy.restype = None

        lib.lfm3_model_capabilities_json.argtypes = [C.c_void_p, C.c_char_p, C.c_size_t]
        lib.lfm3_model_capabilities_json.restype = C.c_int32

        lib.lfm3_model_last_statistics_json.argtypes = [C.c_void_p, C.c_char_p, C.c_size_t]
        lib.lfm3_model_last_statistics_json.restype = C.c_int32

        lib.lfm3_count_tokens_json.argtypes = [
            C.c_void_p, C.POINTER(Lfm3Message), C.c_size_t, C.POINTER(Lfm3GenerateOptions),
            C.c_char_p, C.c_size_t, C.c_char_p, C.c_size_t,
        ]
        lib.lfm3_count_tokens_json.restype = C.c_int32

        lib.lfm3_cache_create.argtypes = [C.c_void_p, C.POINTER(C.c_void_p), C.c_char_p, C.c_size_t]
        lib.lfm3_cache_create.restype = C.c_int32

        lib.lfm3_cache_destroy.argtypes = [C.c_void_p]
        lib.lfm3_cache_destroy.restype = None

        lib.lfm3_cache_query_json.argtypes = [C.c_void_p, C.c_char_p, C.c_size_t, C.c_char_p, C.c_size_t]
        lib.lfm3_cache_query_json.restype = C.c_int32

        lib.lfm3_cache_reset.argtypes = [C.c_void_p, C.c_char_p, C.c_size_t]
        lib.lfm3_cache_reset.restype = C.c_int32

        lib.lfm3_cache_rebuild.argtypes = [
            C.c_void_p, C.c_char_p, C.c_uint32, C.POINTER(C.c_void_p), C.c_char_p, C.c_size_t,
        ]
        lib.lfm3_cache_rebuild.restype = C.c_int32

        lib.lfm3_cache_save.argtypes = [C.c_void_p, C.c_char_p, C.c_char_p, C.c_size_t, C.c_char_p, C.c_size_t]
        lib.lfm3_cache_save.restype = C.c_int32

        lib.lfm3_cache_load.argtypes = [C.c_void_p, C.c_char_p, C.POINTER(C.c_void_p), C.c_char_p, C.c_size_t]
        lib.lfm3_cache_load.restype = C.c_int32

        lib.lfm3_stream_create.argtypes = [
            C.c_void_p, C.POINTER(Lfm3Message), C.c_size_t, C.POINTER(Lfm3GenerateOptions),
            C.POINTER(C.c_void_p), C.c_char_p, C.c_size_t,
        ]
        lib.lfm3_stream_create.restype = C.c_int32

        lib.lfm3_stream_next.argtypes = [C.c_void_p, C.POINTER(Lfm3StreamEvent), C.c_char_p, C.c_size_t]
        lib.lfm3_stream_next.restype = C.c_int32

        lib.lfm3_stream_cancel.argtypes = [C.c_void_p]
        lib.lfm3_stream_cancel.restype = None

        lib.lfm3_stream_statistics_json.argtypes = [C.c_void_p, C.c_char_p, C.c_size_t]
        lib.lfm3_stream_statistics_json.restype = C.c_int32

        lib.lfm3_stream_destroy.argtypes = [C.c_void_p]
        lib.lfm3_stream_destroy.restype = None

        lib.lfm3_count_tokens_request_json.argtypes = [
            C.c_void_p, C.c_char_p, C.c_void_p, C.c_char_p, C.c_size_t, C.c_char_p, C.c_size_t,
        ]
        lib.lfm3_count_tokens_request_json.restype = C.c_int32

        lib.lfm3_stream_create_json.argtypes = [
            C.c_void_p, C.c_char_p, C.c_void_p, C.POINTER(C.c_void_p), C.c_char_p, C.c_size_t,
        ]
        lib.lfm3_stream_create_json.restype = C.c_int32

        lib.lfm3_stream_next_json.argtypes = [
            C.c_void_p, C.POINTER(C.c_void_p), C.c_char_p, C.c_size_t,
        ]
        lib.lfm3_stream_next_json.restype = C.c_int32

        lib.lfm3_generate_json.argtypes = [
            C.c_void_p, C.c_char_p, C.c_void_p, C.POINTER(C.c_void_p), C.c_char_p, C.c_size_t,
        ]
        lib.lfm3_generate_json.restype = C.c_int32

        lib.lfm3_string_free.argtypes = [C.c_void_p]
        lib.lfm3_string_free.restype = None

        _LIB = lib
        return _LIB
