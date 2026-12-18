"""Python bridge to llama.cpp's Windows program library (llama.dll), using ctypes.

Why: the ready-made Python package (llama-cpp-python) is too old for Qwen 3.5 and 4,
and the laptop has no C compiler. So we load the official prebuilt DLLs and describe
the few C functions and structs we need by hand.

IMPORTANT: the struct layouts below copy `laptop/llama_cpp/llama.h` and `ggml.h` of
build b13146 field by field. A different llama.cpp build may change them: then
re-check these classes against the new headers before running anything.
"""

import ctypes
import os
from ctypes import (CFUNCTYPE, POINTER, Structure, c_bool, c_char, c_char_p, c_float,
                    c_int, c_int8, c_int32, c_int64, c_size_t, c_uint32, c_void_p)
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[1]
DLL_DIR = PROJECT / "laptop" / "llama_cpp" / "bin"

llama_token = c_int32
GGML_TYPE_F32 = 0

# Signature of the callback llama.cpp calls for every internal tensor:
#   bool callback(struct ggml_tensor * t, bool ask, void * user_data)
# ask=True: "do you want to see this tensor?"  ask=False: "here it is, computed".
EvalCallback = CFUNCTYPE(c_bool, c_void_p, c_bool, c_void_p)

# void log_callback(enum ggml_log_level level, const char * text, void * user_data)
LogCallback = CFUNCTYPE(None, c_int, c_char_p, c_void_p)


# ---- Structs (copied from llama.h / ggml.h, build b13146; MIT licence, see THIRD_PARTY.md) ----

class ModelParams(Structure):
    """struct llama_model_params"""
    _fields_ = [
        ("devices", c_void_p),
        ("tensor_buft_overrides", c_void_p),
        ("n_gpu_layers", c_int32),
        ("split_mode", c_int),
        ("load_mode", c_int),
        ("lazy_mode", c_int),
        ("main_gpu", c_int32),
        ("tensor_split", c_void_p),
        ("progress_callback", c_void_p),
        ("progress_callback_user_data", c_void_p),
        ("kv_overrides", c_void_p),
        ("vocab_only", c_bool),
        ("check_tensors", c_bool),
        ("use_extra_bufts", c_bool),
        ("no_host", c_bool),
        ("no_alloc", c_bool),
        ("load_mtp", c_bool),
    ]


class ContextParams(Structure):
    """struct llama_context_params"""
    _fields_ = [
        ("n_ctx", c_uint32),
        ("n_batch", c_uint32),
        ("n_ubatch", c_uint32),
        ("n_seq_max", c_uint32),
        ("n_rs_seq", c_uint32),
        ("n_outputs_max", c_uint32),
        ("n_outputs_max_per_seq", c_uint32),
        ("n_threads", c_int32),
        ("n_threads_batch", c_int32),
        ("ctx_type", c_int),
        ("rope_scaling_type", c_int),
        ("pooling_type", c_int),
        ("attention_type", c_int),
        ("flash_attn_type", c_int),
        ("rope_freq_base", c_float),
        ("rope_freq_scale", c_float),
        ("yarn_ext_factor", c_float),
        ("yarn_attn_factor", c_float),
        ("yarn_beta_fast", c_float),
        ("yarn_beta_slow", c_float),
        ("yarn_orig_ctx", c_uint32),
        ("cb_eval", EvalCallback),
        ("cb_eval_user_data", c_void_p),
        ("type_k", c_int),
        ("type_v", c_int),
        ("moe_cache_size", c_size_t),
        ("moe_cache_cpu_share", c_float),
        ("abort_callback", c_void_p),
        ("abort_callback_data", c_void_p),
        ("embeddings", c_bool),
        ("offload_kqv", c_bool),
        ("no_perf", c_bool),
        ("op_offload", c_bool),
        ("swa_full", c_bool),
        ("kv_unified", c_bool),
        ("samplers", c_void_p),
        ("n_samplers", c_size_t),
        ("ctx_other", c_void_p),
    ]


class Batch(Structure):
    """struct llama_batch"""
    _fields_ = [
        ("n_tokens", c_int32),
        ("token", POINTER(llama_token)),
        ("embd", POINTER(c_float)),
        ("pos", POINTER(c_int32)),
        ("n_seq_id", POINTER(c_int32)),
        ("seq_id", POINTER(POINTER(c_int32))),
        ("logits", POINTER(c_int8)),
    ]


class Tensor(Structure):
    """struct ggml_tensor (only read: type, shape and name)"""
    _fields_ = [
        ("type", c_int),
        ("buffer", c_void_p),
        ("ne", c_int64 * 4),       # shape: ne[0] = row length, ne[1] = number of rows
        ("nb", c_size_t * 4),      # strides in bytes
        ("op", c_int),
        ("op_params", c_int32 * 16),
        ("flags", c_int32),
        ("src", c_void_p * 10),
        ("view_src", c_void_p),
        ("view_offs", c_size_t),
        ("data", c_void_p),
        ("name", c_char * 64),
        ("extra", c_void_p),
        ("padding", c_char * 8),
    ]


# ---- Loading the DLLs and declaring the functions ----

def _declare(lib, name, restype, argtypes):
    """Tell ctypes the C signature of one function."""
    fn = getattr(lib, name)
    fn.restype, fn.argtypes = restype, argtypes
    return fn


def load():
    """Load llama.dll and ggml-base.dll; return an object with typed functions."""
    os.add_dll_directory(str(DLL_DIR))   # so llama.dll finds ggml*.dll next to it
    llama = ctypes.CDLL(str(DLL_DIR / "llama.dll"))
    ggml = ctypes.CDLL(str(DLL_DIR / "ggml-base.dll"))

    # The CPU code sits in ggml-cpu-<processor>.dll files; this picks the best one
    backend = ctypes.CDLL(str(DLL_DIR / "ggml.dll"))
    load_all = _declare(backend, "ggml_backend_load_all_from_path", None, [c_char_p])
    load_all(str(DLL_DIR).encode())

    class Api:
        pass

    api = Api()
    p = c_void_p
    for lib, name, res, args in [
        (llama, "llama_backend_init", None, []),
        (llama, "llama_log_set", None, [LogCallback, c_void_p]),
        (llama, "llama_model_default_params", ModelParams, []),
        (llama, "llama_context_default_params", ContextParams, []),
        (llama, "llama_model_load_from_file", p, [c_char_p, ModelParams]),
        (llama, "llama_init_from_model", p, [p, ContextParams]),
        (llama, "llama_model_free", None, [p]),
        (llama, "llama_free", None, [p]),
        (llama, "llama_model_get_vocab", p, [p]),
        (llama, "llama_model_n_embd", c_int32, [p]),
        (llama, "llama_model_n_layer", c_int32, [p]),
        (llama, "llama_model_meta_val_str", c_int32, [p, c_char_p, ctypes.c_char_p, c_size_t]),
        (llama, "llama_vocab_n_tokens", c_int32, [p]),
        (llama, "llama_vocab_is_eog", c_bool, [p, llama_token]),
        (llama, "llama_tokenize", c_int32,
         [p, c_char_p, c_int32, POINTER(llama_token), c_int32, c_bool, c_bool]),
        (llama, "llama_token_to_piece", c_int32,
         [p, llama_token, ctypes.c_char_p, c_int32, c_int32, c_bool]),
        (llama, "llama_batch_get_one", Batch, [POINTER(llama_token), c_int32]),
        (llama, "llama_decode", c_int32, [p, Batch]),
        (llama, "llama_get_logits_ith", POINTER(c_float), [p, c_int32]),
        (llama, "llama_get_memory", p, [p]),
        (llama, "llama_memory_clear", None, [p, c_bool]),
        (llama, "llama_set_adapter_cvec", c_int32,
         [p, POINTER(c_float), c_size_t, c_int32, c_int32, c_int32]),
        (ggml, "ggml_get_name", c_char_p, [p]),
        (ggml, "ggml_nbytes", c_size_t, [p]),
        (ggml, "ggml_is_contiguous", c_bool, [p]),
        (ggml, "ggml_backend_tensor_get", None, [p, p, c_size_t, c_size_t]),
        (ggml, "ggml_backend_tensor_set", None, [p, p, c_size_t, c_size_t]),
    ]:
        setattr(api, name, _declare(lib, name, res, args))
    return api
