"""Make Qwen 4 (Qwen4-35B-A3B) look like a normal model to the lens code.

Why Qwen 4 needs this:
- Between layers it carries 4 parallel "hyper-connection" streams, so each
  layer outputs 4 x 2048 = 8192 numbers per token instead of 2048.
- After the last layer a "mixer" (hyper_connection_mixer) normalises and
  combines the 4 streams into one 2048-wide vector, which goes straight into
  the output layer (lm_head). There is no separate final norm.

So we expose the 40 decoder layers PLUS the mixer as the list of "layers".
Layer 40 (the mixer) is the lens target; layers 0-39 are the sources. The
Jacobians are then 2048 x 8192, handled by rect_fit.py.
"""

import os

import torch
import transformers
from torch import nn


class Qwen4LensModel:
    """Implements jlens's LensModel interface for Qwen 4."""

    def __init__(self, hf_model, tokenizer):
        self.tokenizer = tokenizer
        self._hf_model = hf_model.eval()
        for param in hf_model.parameters():  # we need gradients for activations only
            param.requires_grad_(False)

        # Find the text decoder: plain causal LM has .model, the multimodal
        # wrapper has .model.language_model
        text = hf_model.model
        if hasattr(text, "language_model"):
            text = text.language_model
        self._text = text
        self._lm_head = hf_model.lm_head

        # 40 decoder layers + the mixer. A new ModuleList only holds
        # references, nothing is copied.
        self.layers = nn.ModuleList([*text.layers, text.hyper_connection_mixer])
        self.n_layers = len(self.layers)  # 41
        self.d_model = text.config.hidden_size  # 2048, width of the target

    def __repr__(self):
        return f"Qwen4LensModel(n_layers={self.n_layers} incl. mixer, d_model={self.d_model})"

    def encode(self, text, *, max_length=512):
        ids = self.tokenizer(text, return_tensors="pt", truncation=True, max_length=max_length)
        return ids.input_ids

    def forward(self, input_ids):
        return self._text(input_ids=input_ids, use_cache=False)

    def unembed(self, residual):
        # The mixer already normalised, so the output layer is all that is left
        return self._lm_head(residual.to(self._lm_head.weight.dtype))

    def logit_lens(self, residual):
        """Plain logit lens for a layer's 4-stream output (8192 wide): mix the
        streams the way the model does after its last layer, then unembed.
        At the last decoder layer this is exactly the model's own output."""
        mixer = self.layers[-1]
        return self.unembed(mixer(residual.to(self._lm_head.weight.dtype)))


def tokenizer_source():
    """Where to get the tokenizer.

    Qwen 4's official tokenizer runs custom code from the model page
    (trust_remote_code) and needs tiktoken. Its README says Qwen 4 uses the
    same vocabulary as Qwen 3.5, and we checked that plain text gives the
    same token ids (only special chat tags like <think> differ). So we use
    the Qwen 3.5 tokenizer. QWEN4_TOKENIZER can point this at a local copy.
    """
    return os.environ.get("QWEN4_TOKENIZER", "Qwen/Qwen3.5-0.8B")


def load_qwen4(source, dtype):
    """Load Qwen 4 text-only (skips the vision tower) and wrap it."""
    tokenizer = transformers.AutoTokenizer.from_pretrained(tokenizer_source())
    hf_model = transformers.AutoModelForCausalLM.from_pretrained(source, dtype=dtype)
    return Qwen4LensModel(hf_model, tokenizer), tokenizer


def sanity_check(model, prompt="The capital of France is"):
    """Our pieces must reproduce the model's own next-word prediction."""
    with torch.no_grad():
        ids = model.encode(prompt)
        final = model.forward(ids).last_hidden_state
        logits = model.unembed(final[0, -1])
    word = model.tokenizer.decode([int(logits.argmax())])
    print(f"sanity check: {prompt!r} -> {word!r}", flush=True)
    return word
