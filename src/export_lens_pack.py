"""Save a lens plus the model's readout as plain numpy arrays (a "lens pack").

Why: PyTorch and llama.cpp each ship their own OpenMP library, and Windows
refuses to load both in one program. So PyTorch runs once here (only to open the
lens file), and the play program (llama.cpp + numpy) only reads this pack.

The readout (final norm + word matrix) is taken from the GGUF file itself: these
are exactly the numbers llama.cpp uses, and we never need the big PyTorch model
(the 4B model would need 8 to 16 GB of RAM in PyTorch).

Usage (laptop, from the project root):
    .venv/Scripts/python src/export_lens_pack.py qwen3.5-4b laptop/models/Qwen3.5-4B-Q4_K_M.gguf
    .venv/Scripts/python src/export_lens_pack.py qwen4-35b-a3b \
        laptop/models/qwen4/UD-Q4_K_M/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf \
        --lens results/qwen4_lens/lens.pt

The pack holds:
    layers     source layers the lens covers
    jacobians  [n_layers, d, width] float16, J_l for each layer (width = d, or 4 d for Qwen 4)
    unembed    [vocab, d] float16, the output word matrix W_U
    gamma, eps the final RMSNorm: norm(x) = gamma * x / sqrt(mean(x^2) + eps)
Qwen 4 has no final norm; its final mixer (which normalises) replaces it:
    mixer_norm [streams, d], mixer_down [low_rank, streams * d], mixer_up [streams * d, low_rank], eps

One-stream models get a single .npz file. Qwen 4 gets a folder of .npy files instead,
which play.py opens memory-mapped: only the layers in use are read into RAM, leaving
the rest of the laptop's memory for the 35 GB model.
"""

import argparse
from pathlib import Path

import numpy as np
from gguf import GGUFReader
from gguf.quants import dequantize

import common

PACK_DIR = Path(__file__).resolve().parents[1] / "laptop" / "lens_packs"


def as_float(tensor, dtype=np.float32):
    """A GGUF tensor as a plain numpy array (dequantized if compressed)."""
    return dequantize(tensor.data, tensor.tensor_type).astype(dtype)


def read_gguf_readout(path):
    """The readout parts of a GGUF file: word matrix, eps, and the final norm or mixer."""
    reader = GGUFReader(path)
    tensors = {t.name: t for t in reader.tensors}
    eps_key = next(k for k in reader.fields if k.endswith("layer_norm_rms_epsilon"))
    field = reader.fields[eps_key]
    parts = {"eps": np.float32(field.parts[field.data[0]][0])}

    # --- The word matrix: "output" if separate, else shared with the input ("tied") ---
    word = tensors.get("output.weight") or tensors["token_embd.weight"]
    parts["unembed"] = as_float(word, np.float16)                          # [vocab, d]

    if "output_hc_norm.weight" in tensors:
        # --- Qwen 4: the final mixer of the 4 streams (llama.cpp folds Qwen's "1 + w" in) ---
        d = parts["unembed"].shape[1]                                      # stored flat: 4 d
        parts["mixer_norm"] = as_float(tensors["output_hc_norm.weight"]).reshape(-1, d)
        parts["mixer_down"] = as_float(tensors["output_hc_down.weight"])   # [low_rank, streams*d]
        parts["mixer_up"] = as_float(tensors["output_hc_up.weight"])       # [streams*d, low_rank]
    else:
        # --- The final norm: llama.cpp stores the full multiplier ("1 + w" included) ---
        parts["gamma"] = as_float(tensors["output_norm.weight"])
    return parts


def save_pack(out_name, parts, folder):
    """Write the pack as one .npz file, or as a folder of .npy files (memory-mappable)."""
    PACK_DIR.mkdir(parents=True, exist_ok=True)
    if not folder:
        out = PACK_DIR / f"{out_name}.npz"
        np.savez(out, **parts)
        return out, out.stat().st_size
    out = PACK_DIR / out_name
    out.mkdir(exist_ok=True)
    for key, value in parts.items():
        np.save(out / f"{key}.npy", value)
    return out, sum(f.stat().st_size for f in out.iterdir())


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("model", help="short name, e.g. qwen3.5-4b or qwen4-35b-a3b")
    parser.add_argument("gguf", help="the GGUF file the pack will be used with (Qwen 4: part 1)")
    parser.add_argument("--lens", help="lens file (default: the published one)")
    args = parser.parse_args()

    lens = common.load_lens(args.model, args.lens)
    parts = read_gguf_readout(args.gguf)
    d = parts["unembed"].shape[1]
    print(f"readout from GGUF: d={d}, vocab={parts['unembed'].shape[0]}, eps={parts['eps']}, "
          f"{'mixer' if 'mixer_norm' in parts else 'final norm'}")
    assert d == lens.d_model, "lens and model widths differ"

    layers = lens.source_layers
    parts["layers"] = np.array(layers)
    # float16 layer by layer: a float32 copy of all 40 Qwen 4 layers alone would be 2.7 GB
    parts["jacobians"] = np.stack([lens.jacobians[l].numpy().astype(np.float16) for l in layers])
    out, size = save_pack(args.model, parts, folder="mixer_norm" in parts)
    print(f"saved {out} ({size / 1e6:.0f} MB, layers {layers[0]} to {layers[-1]}, "
          f"J {tuple(parts['jacobians'].shape[1:])})")


if __name__ == "__main__":
    main()
