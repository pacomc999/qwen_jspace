"""Test the Qwen 4 adapter on a TINY random Qwen 4 (same architecture, few MB).

Checks, without downloading the 113 GB model:
1. the adapter's pieces reproduce the model's own logits (forward is right),
2. rect_fit gives J_l of shape [hidden, 4 * hidden] (hyper-connections handled),
3. one row of J_l matches a brute-force finite-difference check (gradients right),
4. the fitted lens can be applied and decoded.
Needs transformers from GitHub main (Qwen 4 support):
    python tests/test_qwen4_tiny.py
"""

import os
import sys

import torch
import transformers

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
import rect_fit  # noqa: E402
from qwen4_lens_model import Qwen4LensModel, tokenizer_source  # noqa: E402

# Config: local download folder if set, else the Hugging Face page
QWEN4_CONFIG = os.environ.get("QWEN4_DIR", "Qwen/Qwen4-35B-A3B")

PROMPT = "The Eiffel Tower is a wrought-iron lattice tower in Paris, named after Gustave Eiffel, who built it."


def tiny_qwen4():
    """Real Qwen 4 config, shrunk: 4 layers, width 64, 8 experts, small n-gram table."""
    config = transformers.AutoConfig.from_pretrained(QWEN4_CONFIG).text_config
    shrink = {
        "hidden_size": 64, "num_hidden_layers": 4, "num_experts": 8, "num_experts_per_tok": 2,
        "moe_intermediate_size": 32, "shared_expert_intermediate_size": 32, "hc_lowrank": 16,
        "num_attention_heads": 4, "num_key_value_heads": 2, "head_dim": 16,
        "linear_num_key_heads": 2, "linear_num_value_heads": 4,
        "linear_key_head_dim": 16, "linear_value_head_dim": 16,
        "ple_embed_dim": 64, "ngram_vocab_size_base": 5000, "split_ngram_parts": 2,
        "layer_types": ["linear_attention", "linear_attention", "linear_attention", "full_attention"],
        "ple_layer_ids": [2],
    }
    for key, value in shrink.items():
        if hasattr(config, key):
            setattr(config, key, value)
    torch.manual_seed(0)
    return transformers.AutoModelForCausalLM.from_config(config, dtype=torch.float32)


def main():
    tokenizer = transformers.AutoTokenizer.from_pretrained(tokenizer_source())
    hf_model = tiny_qwen4().eval()
    model = Qwen4LensModel(hf_model, tokenizer)
    print(model)
    ids = model.encode(PROMPT, max_length=32)

    # --- 1. Adapter forward + unembed == the model's own logits ---
    with torch.no_grad():
        own = hf_model(input_ids=ids, use_cache=False).logits
        ours = model.unembed(model.forward(ids).last_hidden_state)
    print("1. logits match:", torch.allclose(own, ours, atol=1e-4))
    assert torch.allclose(own, ours, atol=1e-4)

    # --- 2. Shapes of the rectangular Jacobians ---
    target = model.n_layers - 1
    layers = [0, 2]
    jac, _ = rect_fit.jacobian_for_prompt(model, PROMPT, layers, target, dim_batch=16, max_seq_len=32)
    hidden = model.d_model
    print("2. J shapes:", {l: tuple(j.shape) for l, j in jac.items()})
    assert all(j.shape == (hidden, 4 * hidden) for j in jac.values())

    # --- 3. Finite differences for one Jacobian entry ---
    # J[row, col] at layer 2 = mean over valid source positions p of
    #   sum over target positions p' >= p of d(out[p', row]) / d(h_2[p, col])
    assert brute_force_matches(model, ids, layer=2, row=5, col=70, expected=jac[2][5, 70])

    # --- 4. Apply the lens ---
    from jlens.lens import JacobianLens

    lens = JacobianLens(jacobians=jac, n_prompts=1, d_model=hidden)
    lens_logits, _, _ = lens.apply(model, PROMPT, layers=layers, positions=[-1])
    print("4. lens readout shapes:", {l: tuple(x.shape) for l, x in lens_logits.items()})
    print("PASS: Qwen 4 adapter works on a tiny model")


def brute_force_matches(model, ids, layer, row, col, expected, eps=1e-3):
    """Nudge h_layer[p, col] by +-eps at each valid p and measure the output change."""
    from jlens.fitting import valid_position_mask

    valid = valid_position_mask(ids.shape[1]).nonzero(as_tuple=True)[0]
    total = 0.0
    for p in valid.tolist():
        outs = []
        for sign in (1, -1):
            def nudge(module, inputs, output, p=p, sign=sign):
                output = output.clone()
                output[0, p, col] += sign * eps
                return output

            handle = model.layers[layer].register_forward_hook(nudge)
            with torch.no_grad():
                outs.append(model.forward(ids).last_hidden_state[0, :, row])
            handle.remove()
        derivative = (outs[0] - outs[1]) / (2 * eps)
        total += float(derivative[valid].sum())  # target positions p' in the valid set
    brute = total / len(valid)
    print(f"3. finite difference {brute:.5f} vs rect_fit {float(expected):.5f}")
    return abs(brute - float(expected)) < 1e-2 * max(1.0, abs(brute))


if __name__ == "__main__":
    main()
