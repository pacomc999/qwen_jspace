"""Shared helpers: load a Qwen model, wrap it for jlens, load a lens.

Every other script imports from here, so model loading works the same way
on the laptop and on the cluster.
"""

import os
import sys

import torch
import transformers

import jlens

# ---------------------------------------------------------------------------
# Known models and where their published lenses live on Hugging Face.
# Keys are short names we type on the command line.
# ---------------------------------------------------------------------------
LENS_REPO = "neuronpedia/jacobian-lens"

MODELS = {
    "qwen3.5-0.8b": {
        "hf_name": "Qwen/Qwen3.5-0.8B",
        "lens_file": "qwen3.5-0.8b/jlens/Salesforce-wikitext/Qwen3.5-0.8B_jacobian_lens.pt",
    },
    "qwen3.5-2b": {
        "hf_name": "Qwen/Qwen3.5-2B",
        "lens_file": "qwen3.5-2b/jlens/Salesforce-wikitext/Qwen3.5-2B_jacobian_lens.pt",
    },
    "qwen3.5-4b": {
        "hf_name": "Qwen/Qwen3.5-4B",
        "lens_file": "qwen3.5-4b/jlens/Salesforce-wikitext/Qwen3.5-4B_jacobian_lens.pt",
    },
    # Qwen 4 uses our own lens (another one: huggingface.co/KonoeIntelligence/jlens).
    "qwen4-35b-a3b": {
        "hf_name": "Qwen/Qwen4-35B-A3B",
        "lens_file": None,
    },
}


def model_info(short_name):
    """Look up a model by short name, or treat it as a raw Hugging Face name."""
    if short_name in MODELS:
        return MODELS[short_name]
    return {"hf_name": short_name, "lens_file": None}


def pick_dtype(name):
    """Turn a dtype name from the command line into a torch dtype."""
    return {"float32": torch.float32, "bfloat16": torch.bfloat16}[name]


def load_model(short_name, dtype="float32", model_dir=None):
    """Load a model and tokenizer and wrap them as a jlens LensModel.

    model_dir: optional local folder (on the cluster the weights sit elsewhere).
    On a CPU, float32 is usually faster than bfloat16 unless the CPU has
    special bfloat16 hardware, so float32 is the default for small models.
    """
    source = model_dir or model_info(short_name)["hf_name"]
    print(f"Loading {source} as {dtype} ...", flush=True)

    # Qwen 4 has 4 parallel residual streams and needs its own adapter
    if short_name.startswith("qwen4"):
        import qwen4_lens_model

        model, tokenizer = qwen4_lens_model.load_qwen4(source, pick_dtype(dtype))
        print(f"  {model}", flush=True)
        qwen4_lens_model.sanity_check(model)
        return model, tokenizer

    tokenizer = transformers.AutoTokenizer.from_pretrained(source)
    hf_model = transformers.AutoModelForCausalLM.from_pretrained(
        source, dtype=pick_dtype(dtype)
    )  # no device_map: weights load on the CPU by default
    model = jlens.from_hf(hf_model, tokenizer)
    print(f"  {model}", flush=True)
    return model, tokenizer


def load_lens(short_name, lens_path=None):
    """Load a lens: our own fitted file if given, else the published one."""
    if lens_path:
        return jlens.JacobianLens.load(lens_path)
    lens_file = model_info(short_name)["lens_file"]
    if lens_file is None:
        sys.exit(f"No published lens for {short_name}; pass --lens path/to/lens.pt")
    return jlens.JacobianLens.from_pretrained(LENS_REPO, filename=lens_file)


def set_threads():
    """Use every core Slurm gave us (or every core on the laptop)."""
    n = int(os.environ.get("SLURM_CPUS_PER_TASK", os.cpu_count()))
    torch.set_num_threads(n)
    return n
