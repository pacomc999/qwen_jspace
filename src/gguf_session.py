"""Run a compressed (GGUF) model with llama.cpp, catch every layer, optionally edit one.

The trick: llama.cpp calls our Python callback for each internal tensor it computes.
For the layer outputs (the residual stream) we
  1. copy the numbers out (reading the middle layers), and
  2. if an edit is registered for that layer, write changed numbers back
     before the next layer uses them (steering / swapping).
Then generation continues as normal, so the model finishes its answer with the edit.

Qwen 4 carries 4 parallel residual streams (hyper-connections): its layer output
holds 4 x 2048 numbers per token, and the session hands out all of them, stream by
stream, as one row of 8192 (the same order our Qwen 4 lens uses).

Pure numpy here; the lens math lives in play.py.
"""

import ctypes
import os
from dataclasses import dataclass, field

import numpy as np

import llama_ffi

# llama.cpp's names for "residual after layer N": most models, and Qwen 4 (all 4 streams)
LAYER_PREFIXES = (b"l_out-", b"l_last-")


@dataclass
class RunResult:
    """What one run produced."""
    prompt_tokens: list
    residuals: dict = field(default_factory=dict)   # {layer: array [n_prompt_tokens, d]}
    extra: dict = field(default_factory=dict)       # {"ffn_out-5": array, ...} see watch=
    first_logits: np.ndarray = None                  # next-word scores after the prompt
    new_tokens: list = field(default_factory=list)
    text: str = ""


class GGUFSession:
    """One loaded GGUF model plus its llama.cpp context."""

    def __init__(self, model_path, n_ctx=1024, n_threads=None, repack=False):
        self.api = api = llama_ffi.load()
        # llama.cpp prints hundreds of loading lines; keep only warnings (3) and errors (4)
        self._log = llama_ffi.LogCallback(
            lambda level, text, _: level >= 3 and print(text.decode(errors="replace"), end=""))
        api.llama_log_set(self._log, None)
        api.llama_backend_init()

        # --- Load the weights (CPU only) ---
        mparams = api.llama_model_default_params()
        mparams.n_gpu_layers = 0
        # Repacking keeps a second, rearranged copy of weights in RAM. For Qwen 4 on this laptop
        # that meant 9.0 GB instead of 1.7 GB, and slower runs. It also shifts scores slightly,
        # so results from before 2026-12-24 (repack on) differ a little.
        mparams.use_extra_bufts = repack
        self.model = api.llama_model_load_from_file(str(model_path).encode(), mparams)
        if not self.model:
            raise RuntimeError(f"llama.cpp could not load {model_path}")
        self.vocab = api.llama_model_get_vocab(self.model)
        self.n_embd = api.llama_model_n_embd(self.model)
        self.n_layer = api.llama_model_n_layer(self.model)
        self.n_vocab = api.llama_vocab_n_tokens(self.vocab)

        # --- Residual width: n_embd per stream, times the number of streams (Qwen 4: 4) ---
        self.arch = self.meta("general.architecture")
        self.n_streams = int(self.meta(f"{self.arch}.hyper_connection.count") or 1)
        self.width = self.n_embd * self.n_streams

        # --- Our callback: must stay referenced, or Python frees it mid-run ---
        self._callback = llama_ffi.EvalCallback(self._on_tensor)
        self._capture = False      # copy layer outputs during this decode?
        self._positions = []       # absolute token positions of the current batch
        self._edits = {}           # {layer: fn(h [rows, d], positions) -> new h}
        self._residuals = {}
        self._watch = ()           # extra tensor names to copy out (for looking inside)
        self._extra = {}
        self._error = None

        # --- Context: one batch holds a whole prompt, so rows = prompt tokens ---
        cparams = api.llama_context_default_params()
        threads = n_threads or os.cpu_count()
        cparams.n_ctx = cparams.n_batch = cparams.n_ubatch = n_ctx
        cparams.n_threads = cparams.n_threads_batch = threads
        cparams.cb_eval = self._callback
        self.ctx = api.llama_init_from_model(self.model, cparams)
        if not self.ctx:
            raise RuntimeError("llama.cpp could not create a context")

    def meta(self, key):
        """One setting from the GGUF file as text, or None if the file lacks it."""
        buf = ctypes.create_string_buffer(256)
        n = self.api.llama_model_meta_val_str(self.model, key.encode(), buf, len(buf))
        return buf.value.decode() if n >= 0 else None

    # ---- Tokens ----

    def tokenize(self, text):
        """Text to token ids, the way the model reads it."""
        raw = text.encode("utf-8")
        buf = (llama_ffi.llama_token * (len(raw) + 16))()
        n = self.api.llama_tokenize(self.vocab, raw, len(raw), buf, len(buf), True, True)
        if n < 0:
            raise RuntimeError("tokenize buffer too small")
        return list(buf[:n])

    def piece(self, token):
        """One token id back to its text."""
        buf = ctypes.create_string_buffer(64)
        n = self.api.llama_token_to_piece(self.vocab, token, buf, 64, 0, False)
        return buf.raw[:max(n, 0)].decode("utf-8", errors="replace")

    # ---- The callback (called by llama.cpp from inside llama_decode) ----

    def _on_tensor(self, tensor_ptr, ask, _user_data):
        name = self.api.ggml_get_name(tensor_ptr) or b""
        if self._capture and self._watch and name.decode().startswith(self._watch):
            if not ask:                       # copy a watched tensor, never edit it
                self._extra[name.decode()] = self._copy_out(tensor_ptr)
            return True
        # Only exact layer outputs, e.g. "l_last-12", not copies like "l_last-12 (reshaped)"
        prefix = next((p for p in LAYER_PREFIXES if name.startswith(p)), None)
        if prefix is None or not name[len(prefix):].isdigit():
            return not ask                    # ask: "no thanks"; otherwise: carry on
        if ask:
            return True                       # yes, show us every layer output
        try:
            self._handle_layer(tensor_ptr, int(name[len(prefix):]))
        except Exception as exc:              # errors here would vanish silently
            self._error = exc
        return True

    def _copy_out(self, tensor_ptr):
        """A float32 tensor as a numpy array [rows, row_length]."""
        t = llama_ffi.Tensor.from_address(tensor_ptr)
        h = np.empty((t.ne[1], t.ne[0]), dtype=np.float32)
        self.api.ggml_backend_tensor_get(tensor_ptr, h.ctypes.data, 0, h.nbytes)
        return h

    def _handle_layer(self, tensor_ptr, layer):
        """Copy one layer's output out, apply an edit if any, write it back."""
        t = llama_ffi.Tensor.from_address(tensor_ptr)
        # Shape: [n_embd, rows] for one stream; [n_embd, 4 streams, rows] for Qwen 4
        size = t.ne[0] * t.ne[1] * t.ne[2] * t.ne[3]
        if t.type != llama_ffi.GGML_TYPE_F32 or t.ne[0] != self.n_embd or size % self.width:
            return
        if not self.api.ggml_is_contiguous(tensor_ptr):
            raise RuntimeError(f"layer {layer} output is not contiguous")
        h = np.empty((size // self.width, self.width), dtype=np.float32)
        self.api.ggml_backend_tensor_get(tensor_ptr, h.ctypes.data, 0, h.nbytes)

        # The last layer keeps only the rows llama.cpp outputs (the final token)
        rows = h.shape[0]
        positions = self._positions if rows == len(self._positions) else self._positions[-rows:]
        if self._capture:
            self._residuals[layer] = h.copy()
        if layer in self._edits:
            new_h = np.ascontiguousarray(self._edits[layer](h, positions), dtype=np.float32)
            self.api.ggml_backend_tensor_set(tensor_ptr, new_h.ctypes.data, 0, new_h.nbytes)

    # ---- Running ----

    def _decode(self, tokens, start_pos):
        """Feed tokens to the model (one batch). Positions continue from start_pos."""
        self._positions = list(range(start_pos, start_pos + len(tokens)))
        arr = (llama_ffi.llama_token * len(tokens))(*tokens)
        status = self.api.llama_decode(self.ctx, self.api.llama_batch_get_one(arr, len(tokens)))
        if self._error:
            err, self._error = self._error, None
            raise err
        if status != 0:
            raise RuntimeError(f"llama_decode failed with status {status}")

    def _last_logits(self):
        ptr = self.api.llama_get_logits_ith(self.ctx, -1)
        return np.ctypeslib.as_array(ptr, shape=(self.n_vocab,)).copy()

    def run(self, prompt, max_new_tokens=0, edits=None, edit_new_tokens=True, watch=(),
            on_token=None):
        """Read a prompt (catching all layers), then greedily write up to max_new_tokens.

        prompt: text, or a list of token ids.
        edits: {layer: fn(h, positions) -> new h}. They act on the prompt, and also on
        each new token if edit_new_tokens is True.
        watch: extra llama.cpp tensor names to copy during the prompt, e.g.
        ("attn_residual-", "ffn_out-", "model.input_embed"); found in result.extra.
        on_token: called with each new token id as it is written; return False to stop early.
        """
        self.api.llama_memory_clear(self.api.llama_get_memory(self.ctx), True)
        self._edits = dict(edits or {})
        self._residuals = {}
        self._watch, self._extra = tuple(watch), {}

        # --- The prompt: catch every layer ---
        tokens = self.tokenize(prompt) if isinstance(prompt, str) else list(prompt)
        self._capture = True
        self._decode(tokens, 0)
        self._capture = False
        result = RunResult(prompt_tokens=tokens, residuals=self._residuals, extra=self._extra,
                           first_logits=self._last_logits())

        # --- Generation: always pick the most likely next word ---
        if not edit_new_tokens:
            self._edits = {}
        logits, pos = result.first_logits, len(tokens)
        for _ in range(max_new_tokens):
            token = int(np.argmax(logits))
            if self.api.llama_vocab_is_eog(self.vocab, token):
                break
            result.new_tokens.append(token)
            if on_token is not None and on_token(token) is False:
                break
            self._decode([token], pos)
            pos += 1
            logits = self._last_logits()
        result.text = "".join(self.piece(t) for t in result.new_tokens)
        self._edits = {}
        return result

    def run_two_parts(self, first, second, edits=None):
        """Read `first`, then `second` right after it. Returns (scores, scores): the
        next-word scores at the end of each part. One pass, so it costs about one run.

        first, second: lists of token ids. edits: as in run(), on both parts.
        """
        self.api.llama_memory_clear(self.api.llama_get_memory(self.ctx), True)
        self._edits = dict(edits or {})
        try:
            self._decode(first, 0)
            first_scores = self._last_logits()
            self._decode(second, len(first))
            return first_scores, self._last_logits()
        finally:
            self._edits = {}

    def close(self):
        self.api.llama_free(self.ctx)
        self.api.llama_model_free(self.model)
