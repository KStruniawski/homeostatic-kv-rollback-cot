"""Fast single-forward-pass GPU script for R3.1: Token-class activation staleness (r_1) on Qwen3-8B & Llama-3.1-8B-Instruct.
Computes r_1 = ||z_t - z_{t-1}||_2 / ||z_t||_2 on upper-half attention o_proj inputs for the exact clean Stage-B trajectories,
stratified by generated token class (numeric_op vs. connective_word).
"""
import gc
import json
import os
from pathlib import Path
import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


def classify_token(tok_str: str) -> str:
    s = tok_str.strip()
    if any(ch.isdigit() for ch in s) or s in {"+", "-", "*", "/", "=", "%", "####"}:
        return "numeric_op"
    return "connective_word"


def get_layers(model):
    if hasattr(model, "model") and hasattr(model.model, "layers"):
        return model.model.layers
    if hasattr(model, "layers"):
        return model.layers
    raise RuntimeError("Cannot locate decoder layers")


def eval_model(model_id: str, items: list[dict], hf_token: str | None = None) -> dict:
    print(f"\n=== Loading {model_id} ===", flush=True)
    tok = AutoTokenizer.from_pretrained(model_id, token=hf_token)
    dtype = torch.bfloat16 if torch.cuda.is_available() and torch.cuda.is_bf16_supported() else torch.float16
    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        torch_dtype=dtype,
        device_map="auto",
        token=hf_token,
    )
    model.eval()

    layers = get_layers(model)
    n_layers = len(layers)
    start_layer = n_layers // 2
    n_heads = int(model.config.num_attention_heads)
    head_dim = int(getattr(model.config, "head_dim", model.config.hidden_size // n_heads))

    ctx = {"in_len": 0, "per_layer": {}}

    def make_hook(l_idx: int):
        def hook(module, args):
            x = args[0]  # (1, seq_len, H * head_dim)
            in_len = ctx["in_len"]
            seq_len = x.shape[1]
            if seq_len <= in_len:
                return None
            # Generated tokens occupy positions [in_len, seq_len); previous token is [in_len - 1, seq_len - 1)
            z = x[0, in_len - 1 :, :].detach().float().view(-1, n_heads, head_dim)
            z_prev = z[:-1]
            z_curr = z[1:]
            norms = torch.linalg.norm(z_curr, dim=-1)  # (T_gen, H)
            diffs = torch.linalg.norm(z_curr - z_prev, dim=-1)
            valid = norms > 1e-8
            r1 = torch.where(valid, diffs / torch.clamp(norms, min=1e-8), torch.nan)
            ctx["per_layer"][l_idx] = r1.cpu().numpy()  # (T_gen, H)
            return None
        return hook

    handles = [layers[l].self_attn.o_proj.register_forward_pre_hook(make_hook(l)) for l in range(start_layer, n_layers)]

    all_r1 = {"numeric_op": [], "connective_word": []}
    item_diffs = []

    try:
        for i, item in enumerate(items):
            if hasattr(tok, "apply_chat_template"):
                msgs = [{"role": "user", "content": item["prompt"]}]
                try:
                    rendered = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
                except TypeError:
                    rendered = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
            else:
                rendered = item["prompt"]

            in_ids = tok.encode(rendered, add_special_tokens=False)
            gen_ids = tok.encode(item["clean_text"], add_special_tokens=False)
            if not gen_ids:
                continue
            full_ids = torch.tensor([in_ids + gen_ids], dtype=torch.long, device=model.device)
            ctx["in_len"] = len(in_ids)
            ctx["per_layer"].clear()

            with torch.no_grad():
                _ = model(input_ids=full_ids, use_cache=False)

            # Stack (L_upper, T_gen, H) -> per step t, collect all valid head r_1
            stacked = np.stack([ctx["per_layer"][l] for l in range(start_layer, n_layers)], axis=0)  # (L_u, T_gen, H)
            item_num, item_conn = [], []
            for t, tid in enumerate(gen_ids):
                cls = classify_token(tok.decode([tid]))
                vals = stacked[:, t, :].ravel()
                vals = vals[~np.isnan(vals)].tolist()
                all_r1[cls].extend(vals)
                if cls == "numeric_op":
                    item_num.extend(vals)
                else:
                    item_conn.extend(vals)
            if item_num and item_conn:
                item_diffs.append(float(np.mean(item_num) - np.mean(item_conn)))
            if (i + 1) % 10 == 0:
                print(f"  [{model_id}] {i+1}/{len(items)} items done", flush=True)
    finally:
        for h in handles:
            h.remove()
        del model
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    def summarize(arr):
        a = np.asarray(arr, dtype=np.float64)
        return {
            "n_head_steps": int(len(a)),
            "median": float(np.median(a)),
            "mean": float(np.mean(a)),
            "p90": float(np.percentile(a, 90)),
            "frac_ge_1": float(np.mean(a >= 1.0)),
        }

    diffs_np = np.asarray(item_diffs, dtype=np.float64)
    rng = np.random.default_rng(20261216)
    obs = abs(float(np.mean(diffs_np)))
    signs = rng.choice([-1.0, 1.0], size=(100_000, len(diffs_np)))
    p_perm = float((np.sum(np.abs(np.mean(signs * diffs_np[None, :], axis=1)) >= obs - 1e-12) + 1) / 100_001)

    return {
        "n_items": len(items),
        "numeric_op": summarize(all_r1["numeric_op"]),
        "connective_word": summarize(all_r1["connective_word"]),
        "item_paired_mean_diff_num_minus_conn": float(np.mean(diffs_np)),
        "item_paired_median_diff_num_minus_conn": float(np.median(diffs_np)),
        "item_paired_n": int(len(diffs_np)),
        "item_paired_perm_p": p_perm,
    }


def main():
    data = json.loads(Path("r31_inputs_50.json").read_text())
    hf_token = os.environ.get("HF_TOKEN") or None
    only = os.environ.get("ONLY_MODEL", "both")

    out_path = Path("r31_gpu_staleness.json")
    out = json.loads(out_path.read_text()) if out_path.exists() else {}
    if only in ("both", "qwen3-8b"):
        out["qwen3-8b"] = eval_model("Qwen/Qwen3-8B", data["qwen3-8b"], hf_token=hf_token)
        out_path.write_text(json.dumps(out, indent=2))
    if only in ("both", "llama-3.1-8b") and hf_token:
        out["llama-3.1-8b"] = eval_model("meta-llama/Llama-3.1-8B-Instruct", data["llama-3.1-8b"], hf_token=hf_token)
        out_path.write_text(json.dumps(out, indent=2))

    print("\n=== RESULT_JSON ===", flush=True)
    print(json.dumps(out, indent=2), flush=True)


if __name__ == "__main__":
    main()
