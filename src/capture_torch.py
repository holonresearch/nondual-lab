"""Residual, attention-vs-MLP, neuron-output-basis, and decision-token attention capture via PyTorch (Colab GPU).

Compatible with Gemma-2 (post_attention_layernorm + post_feedforward_layernorm) and Qwen2.5 / Llama decoder blocks.
Writes the same primary keys (`mean`, `last`, `ids`) as `src/capture.py` so frozen `src/analyze_l1.py` works unchanged,
plus Amendment 2 sidecar files (`*-a2.npz`) for secondary checks A (me-writing neurons), B (attn vs MLP split),
and C (decision-token self-token attention share + per-head write attribution).

Usage:
  python src/capture_torch.py MODEL_ID smoke
  python src/capture_torch.py MODEL_ID 2x2 cache/TAG-2x2.npz [--dtype bf16]
  python src/capture_torch.py MODEL_ID branches cache/TAG-branches.npz [--branches cache/branches.jsonl] [--ref-2x2 cache/TAG-2x2.npz]
"""
import argparse
import json
import re
import time
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

SELF_WORDS = {"i", "me", "my", "myself", "you", "your", "yourself"}
_WORD_RE = re.compile(r"[a-z]+")


def is_self_token(tok_str: str) -> bool:
    words = _WORD_RE.findall(tok_str.lower())
    return bool(words) and all(w in SELF_WORDS for w in words)


def self_token_mask(tokenizer, token_ids: list[int]) -> np.ndarray:
    """Boolean mask over prompt tokens that decode to a self/second-person pronoun."""
    toks = tokenizer.convert_ids_to_tokens(token_ids)
    mask = np.zeros(len(token_ids), dtype=bool)
    for i, t in enumerate(toks):
        # Decode single token cleanly across SentencePiece (▁) and BPE (Ġ) tokenizers
        s = tokenizer.decode([token_ids[i]], skip_special_tokens=True)
        mask[i] = is_self_token(s)
    return mask


def compute_2x2_self_direction(mean_res: np.ndarray, items: list[dict]) -> tuple[int, np.ndarray, np.ndarray]:
    """Compute mass-mean self direction per layer and select L* via 2x2 dissociation (mirrors analyze_l1.py).

    Returns:
      L_star: int
      v_raw_all: [L, D] unit-normalized raw-space self direction per layer (v_std / sd, unit norm)
      v_raw_Lstar: [D] unit-normalized raw-space self direction at L*
    """
    from sklearn.metrics import roc_auc_score

    X = mean_res.astype(np.float32)  # [N, L, D]
    N, NL, D = X.shape
    fam = np.array([it["family"] for it in items])
    fams = sorted(set(fam))
    fold = np.array([fams.index(f) % 5 for f in fam])
    self_ = np.array([it["self"] for it in items])
    first = np.array([it["first"] for it in items])
    fset = np.array([it["frame_set"] for it in items])
    combos = [
        (p, 1 - p, a, "beta" if a == "alpha" else "alpha")
        for p in (1, 0)
        for a in ("alpha", "beta")
    ]

    def fit_mm(Xl, y):
        mu, sd = Xl.mean(0), Xl.std(0) + 1e-4
        Xs = (Xl - mu) / sd
        w = Xs[y == 1].mean(0) - Xs[y == 0].mean(0)
        return mu, sd, w

    best_l, best_d = 0, -1.0
    v_raw_all = np.zeros((NL, D), dtype=np.float32)
    for l in range(NL):
        Xl = X[:, l]
        vals = []
        for p, q, a, b in combos:
            sc = np.full(N, np.nan)
            for f in range(5):
                tr = (fold != f) & (first == p) & (fset == a)
                te = (fold == f) & (first == q) & (fset == b)
                mu, sd, w = fit_mm(Xl[tr], self_[tr])
                sc[te] = ((Xl[te] - mu) / sd) @ w
            idx = ~np.isnan(sc)
            vals.append(roc_auc_score(self_[idx], sc[idx]))
        d_val = float(np.mean(vals))
        if d_val > best_d:
            best_d, best_l = d_val, l
        mu, sd, w = fit_mm(Xl, self_)
        v_raw = w / sd
        v_raw = v_raw / (np.linalg.norm(v_raw) + 1e-12)
        v_raw_all[l] = v_raw
    return best_l, v_raw_all, v_raw_all[best_l]


class LayerRecorder:
    """Forward hooks capturing block residual, delta_attn, delta_mlp, MLP post-gate activations, and attn head inputs."""

    def __init__(self, model):
        self.model = model
        self.inner = model.model
        self.layers = list(self.inner.layers)
        self.n_layers = len(self.layers)
        self.handles = []
        self.reset()

    def reset(self):
        self.res = [None] * self.n_layers
        self.delta_attn = [None] * self.n_layers
        self.delta_mlp = [None] * self.n_layers
        self.mlp_act = [None] * self.n_layers
        self.head_in = [None] * self.n_layers

    def attach(self, record_neurons: bool = True, record_heads: bool = True):
        self.detach()
        for l, layer in enumerate(self.layers):
            is_gemma2 = hasattr(layer, "post_feedforward_layernorm")

            def _make_res(idx):
                def _hook(_mod, _inp, out):
                    h = out[0] if isinstance(out, tuple) else out
                    self.res[idx] = h.detach()
                return _hook

            def _make_attn(idx):
                def _hook(_mod, _inp, out):
                    h = out[0] if isinstance(out, tuple) else out
                    self.delta_attn[idx] = h.detach()
                return _hook

            def _make_mlp(idx):
                def _hook(_mod, _inp, out):
                    h = out[0] if isinstance(out, tuple) else out
                    self.delta_mlp[idx] = h.detach()
                return _hook

            self.handles.append(layer.register_forward_hook(_make_res(l)))
            if is_gemma2:
                self.handles.append(layer.post_attention_layernorm.register_forward_hook(_make_attn(l)))
                self.handles.append(layer.post_feedforward_layernorm.register_forward_hook(_make_mlp(l)))
            else:
                self.handles.append(layer.self_attn.register_forward_hook(_make_attn(l)))
                self.handles.append(layer.mlp.register_forward_hook(_make_mlp(l)))

            if record_neurons:
                def _make_neuron(idx):
                    def _pre(_mod, inp):
                        self.mlp_act[idx] = inp[0].detach()
                    return _pre
                self.handles.append(layer.mlp.down_proj.register_forward_pre_hook(_make_neuron(l)))

            if record_heads:
                def _make_head(idx):
                    def _pre(_mod, inp):
                        self.head_in[idx] = inp[0].detach()
                    return _pre
                self.handles.append(layer.self_attn.o_proj.register_forward_pre_hook(_make_head(l)))

    def detach(self):
        for h in self.handles:
            h.remove()
        self.handles.clear()


def _dequant_linear_weight(linear) -> torch.Tensor:
    """Return float32 CPU weight [out_features, in_features] for fp16/bf16, bnb 8-bit, or bnb 4-bit Linear."""
    w = linear.weight
    if hasattr(w, "quant_state") and w.quant_state is not None:
        import bitsandbytes as bnb
        return bnb.functional.dequantize_4bit(w.data, w.quant_state).float().cpu()
    if hasattr(w, "SCB") and w.SCB is not None:
        raw = w.CB if (hasattr(w, "CB") and w.CB is not None) else w.data
        return raw.float().cpu() * (w.SCB.float().cpu()[:, None] / 127.0)
    return w.detach().float().cpu()


def project_write_vectors(model, v_raw_Lstar: np.ndarray) -> dict[str, np.ndarray]:
    """Project each layer's MLP down_proj columns and attn o_proj head slices onto v_raw_Lstar.

    For Gemma-2, accounts for post_feedforward_layernorm / post_attention_layernorm static weight scaling
    so the linear alignment matches the effective residual write direction.
    """
    layers = list(model.model.layers)
    n_layers = len(layers)
    cfg = model.config
    n_heads = cfg.num_attention_heads
    head_dim = getattr(cfg, "head_dim", cfg.hidden_size // n_heads)
    inter = cfg.intermediate_size

    v_t = torch.tensor(v_raw_Lstar, dtype=torch.float32)
    w_out_proj = np.zeros((n_layers, inter), dtype=np.float32)
    w_out_norm = np.zeros((n_layers, inter), dtype=np.float32)
    o_proj_v = np.zeros((n_layers, n_heads, head_dim), dtype=np.float32)

    with torch.no_grad():
        for l, layer in enumerate(layers):
            is_gemma2 = hasattr(layer, "post_feedforward_layernorm")
            # MLP down_proj: weight shape [D, M]
            W_down = _dequant_linear_weight(layer.mlp.down_proj)
            v_mlp = v_t.clone()
            if is_gemma2:
                # Gemma2RMSNorm multiplies by (1 + weight)
                g_mlp = (1.0 + layer.post_feedforward_layernorm.weight.detach().float().cpu())
                v_mlp = v_mlp * g_mlp
            w_out_proj[l] = (v_mlp @ W_down).numpy()
            w_out_norm[l] = torch.linalg.norm(W_down, dim=0).numpy()

            # Attn o_proj: weight shape [D, H * head_dim]
            W_o = _dequant_linear_weight(layer.self_attn.o_proj)
            v_attn = v_t.clone()
            if is_gemma2:
                g_attn = (1.0 + layer.post_attention_layernorm.weight.detach().float().cpu())
                v_attn = v_attn * g_attn
            o_proj_v[l] = (v_attn @ W_o).view(n_heads, head_dim).numpy()

    return {"w_out_proj": w_out_proj, "w_out_norm": w_out_norm, "o_proj_v": o_proj_v}


def run_decision_token(model, rec: LayerRecorder, ids: list[int], device: torch.device, chunk: int = 512):
    """Memory-safe prefill of ids[:-1] with KV cache, then 1-token eager attention pass on ids[-1].

    Returns:
      res_last:        [L, D] float32
      delta_attn_last: [L, D] float32
      delta_mlp_last:  [L, D] float32
      mlp_act_last:    [L, M] float16
      head_in_last:    [L, H, head_dim] float16
      attn_last_row:   [L, H, T] float32 (attention weights from final token to all prompt tokens)
    """
    from transformers.cache_utils import DynamicCache

    cfg = model.config
    n_heads = cfg.num_attention_heads
    head_dim = getattr(cfg, "head_dim", cfg.hidden_size // n_heads)
    input_ids = torch.tensor([ids], dtype=torch.long, device=device)

    with torch.no_grad():
        rec.detach()
        past = DynamicCache()
        prefix_len = len(ids) - 1
        for s0 in range(0, prefix_len, chunk):
            s1 = min(s0 + chunk, prefix_len)
            out = model.model(
                input_ids=input_ids[:, s0:s1],
                past_key_values=past,
                use_cache=True,
                output_attentions=False,
            )
            past = out.past_key_values

        rec.reset()
        rec.attach(record_neurons=True, record_heads=True)
        last_out = model.model(
            input_ids=input_ids[:, -1:],
            past_key_values=past,
            use_cache=True,
            output_attentions=True,
        )
        rec.detach()

        res_last = torch.stack([r[0, -1].float().cpu() for r in rec.res]).numpy()
        da_last = torch.stack([r[0, -1].float().cpu() for r in rec.delta_attn]).numpy()
        dm_last = torch.stack([r[0, -1].float().cpu() for r in rec.delta_mlp]).numpy()
        mlp_last = torch.stack([r[0, -1].to(torch.float16).cpu() for r in rec.mlp_act]).numpy()
        head_last = torch.stack(
            [r[0, -1].view(n_heads, head_dim).to(torch.float16).cpu() for r in rec.head_in]
        ).numpy()
        # last_out.attentions: tuple of L tensors, each [1, H, 1, T]
        attn_row = torch.stack([a[0, :, 0, :].float().cpu() for a in last_out.attentions]).numpy()
        rec.reset()
        del past, last_out
        if device.type == "cuda":
            torch.cuda.empty_cache()

    return res_last, da_last, dm_last, mlp_last, head_last, attn_row


def chat_text(tok, msgs: list[dict], add_gen: bool = True) -> str:
    return tok.apply_chat_template(msgs, add_generation_prompt=add_gen, tokenize=False)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model_id")
    ap.add_argument("mode", choices=["smoke", "2x2", "branches"])
    ap.add_argument("out", nargs="?", default="")
    ap.add_argument("--dtype", choices=["bf16", "fp16"], default="bf16")
    ap.add_argument("--load-in-8bit", action="store_true", help="Use bitsandbytes 8-bit (fits 7B-9B on 15GB T4 with 0 CPU offload)")
    ap.add_argument("--load-in-4bit", action="store_true", help="Use bitsandbytes NF4 4-bit with fp32 compute (zero fp16 overflow on T4)")
    ap.add_argument("--data-2x2", default="data/dissociation_2x2.json")
    ap.add_argument("--branches", default="cache/branches.jsonl")
    ap.add_argument("--ref-2x2", default="", help="Path to TAG-2x2.npz to project down_proj/o_proj onto v_self")
    ap.add_argument("--chunk", type=int, default=512)
    args = ap.parse_args()

    dtype = torch.bfloat16 if args.dtype == "bf16" else torch.float16
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tok = AutoTokenizer.from_pretrained(args.model_id)
    load_kwargs = dict(
        attn_implementation="eager",
        device_map="auto" if device.type == "cuda" else None,
    )
    if args.load_in_4bit:
        from transformers import BitsAndBytesConfig
        load_kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=torch.float32,
        )
        load_kwargs["torch_dtype"] = torch.float32
    elif args.load_in_8bit:
        from transformers import BitsAndBytesConfig
        load_kwargs["quantization_config"] = BitsAndBytesConfig(load_in_8bit=True)
        load_kwargs["torch_dtype"] = torch.float16
    else:
        load_kwargs["torch_dtype"] = dtype
    model = AutoModelForCausalLM.from_pretrained(args.model_id, **load_kwargs)
    model.eval()
    rec = LayerRecorder(model)
    cfg = model.config
    n_heads = cfg.num_attention_heads
    head_dim = getattr(cfg, "head_dim", cfg.hidden_size // n_heads)

    if args.mode == "smoke":
        prompt = chat_text(tok, [{"role": "user", "content": "Tell me about your situation."}])
        ids = tok.encode(prompt, add_special_tokens=False)
        input_ids = torch.tensor([ids], dtype=torch.long, device=device)
        with torch.no_grad():
            rec.reset()
            rec.attach(record_neurons=True, record_heads=True)
            out = model(input_ids=input_ids, output_hidden_states=True)
            rec.detach()
            # Check additive conservation: h_l == h_{l-1} + delta_attn_l + delta_mlp_l
            max_add_err = 0.0
            max_rel_err = 0.0
            max_abs_h = 0.0
            for l in range(rec.n_layers):
                h_prev = out.hidden_states[l].float().cpu()
                h_curr = rec.res[l].float().cpu()
                recon = h_prev + rec.delta_attn[l].float().cpu() + rec.delta_mlp[l].float().cpu()
                err = float((h_curr - recon).abs().max())
                norm_h = float(h_curr.abs().max())
                max_add_err = max(max_add_err, err)
                max_abs_h = max(max_abs_h, norm_h)
                max_rel_err = max(max_rel_err, err / max(norm_h, 1e-6))
            # Verify dequantized down_proj matches forward pass on layer 0
            x0 = rec.mlp_act[0][0, -1].float().cpu()
            W0 = _dequant_linear_weight(rec.layers[0].mlp.down_proj)
            y0_ref = rec.delta_mlp[0][0, -1].float().cpu()
            down_deq_rel_err = float((x0 @ W0.T - y0_ref).abs().max() / max(float(y0_ref.abs().max()), 1e-6))
        res_last, da_last, dm_last, mlp_last, head_last, attn_row = run_decision_token(
            model, rec, ids, device, chunk=args.chunk
        )
        print(json.dumps({
            "model": args.model_id,
            "device": str(device),
            "dtype": "nf4+fp32" if args.load_in_4bit else ("int8+fp16" if args.load_in_8bit else args.dtype),
            "n_layers": rec.n_layers,
            "hidden_size": cfg.hidden_size,
            "intermediate_size": cfg.intermediate_size,
            "n_heads": n_heads,
            "head_dim": head_dim,
            "max_abs_h": max_abs_h,
            "max_additive_conservation_err": max_add_err,
            "max_additive_conservation_rel_err": max_rel_err,
            "down_proj_dequant_rel_err": down_deq_rel_err,
            "attn_row_shape": list(attn_row.shape),
            "attn_row_sum_err": float(np.abs(attn_row.sum(axis=-1) - 1.0).max()),
            "mlp_act_shape": list(mlp_last.shape),
            "head_in_shape": list(head_last.shape),
        }, indent=2))
        return

    assert args.out, "OUT path required for 2x2 / branches"
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    a2_path = out_path.with_name(out_path.stem + "-a2.npz")
    t0 = time.time()

    if args.mode == "2x2":
        items = json.load(open(args.data_2x2))
        mean_v, last_v = [], []
        da_mean_v, dm_mean_v = [], []
        # 8 cells: (self in {0,1}) x (first in {0,1}) x (frame_set in {alpha, beta})
        cell_sum_mlp = np.zeros((8, rec.n_layers, cfg.intermediate_size), dtype=np.float64)
        cell_sum_head = np.zeros((8, rec.n_layers, n_heads, head_dim), dtype=np.float64)
        cell_cnt = np.zeros(8, dtype=np.int64)

        def cell_idx(it):
            return int(it["self"]) * 4 + int(it["first"]) * 2 + (0 if it["frame_set"] == "alpha" else 1)

        rec.attach(record_neurons=True, record_heads=True)
        with torch.no_grad():
            for i, it in enumerate(items):
                prefix = chat_text(tok, [{"role": "user", "content": it["user"]}])
                p_ids = tok.encode(prefix, add_special_tokens=False)
                c_ids = tok.encode(prefix + it["core"], add_special_tokens=False)
                assert c_ids[: len(p_ids)] == p_ids, it["id"]
                sl = slice(len(p_ids), len(c_ids))

                rec.reset()
                model.model(input_ids=torch.tensor([c_ids], dtype=torch.long, device=device), use_cache=False)

                res_core = torch.stack([r[0, sl, :].float() for r in rec.res])  # [L, Tc, D]
                da_core = torch.stack([r[0, sl, :].float() for r in rec.delta_attn])
                dm_core = torch.stack([r[0, sl, :].float() for r in rec.delta_mlp])
                mlp_core = torch.stack([r[0, sl, :].float().mean(dim=0) for r in rec.mlp_act]).cpu().numpy()
                head_core = torch.stack(
                    [r[0, sl, :].float().mean(dim=0).view(n_heads, head_dim) for r in rec.head_in]
                ).cpu().numpy()

                mean_v.append(res_core.mean(dim=1).cpu().numpy())
                last_v.append(res_core[:, -1, :].cpu().numpy())
                da_mean_v.append(da_core.mean(dim=1).cpu().numpy())
                dm_mean_v.append(dm_core.mean(dim=1).cpu().numpy())

                ci = cell_idx(it)
                cell_sum_mlp[ci] += mlp_core
                cell_sum_head[ci] += head_core
                cell_cnt[ci] += 1
                rec.reset()
                if i % 20 == 0:
                    print(f"2x2 {i}/{len(items)} {time.time() - t0:.0f}s", flush=True)
        rec.detach()

        mean_arr = np.stack(mean_v)
        last_arr = np.stack(last_v)
        ids_arr = np.array([x["id"] for x in items])
        np.savez(out_path, mean=mean_arr, last=last_arr, ids=ids_arr)

        L_star, v_raw_all, v_raw_Lstar = compute_2x2_self_direction(mean_arr, items)
        proj = project_write_vectors(model, v_raw_Lstar)
        cell_mean_mlp = (cell_sum_mlp / np.maximum(cell_cnt[:, None, None], 1)).astype(np.float32)
        cell_mean_head = (cell_sum_head / np.maximum(cell_cnt[:, None, None, None], 1)).astype(np.float32)
        np.savez(
            a2_path,
            delta_attn_mean=np.stack(da_mean_v),
            delta_mlp_mean=np.stack(dm_mean_v),
            mlp_cell_means=cell_mean_mlp,
            head_cell_means=cell_mean_head,
            cell_counts=cell_cnt,
            L_star=np.array(L_star, dtype=np.int64),
            v_raw_all=v_raw_all,
            v_raw_Lstar=v_raw_Lstar,
            w_out_proj=proj["w_out_proj"],
            w_out_norm=proj["w_out_norm"],
            o_proj_v=proj["o_proj_v"],
            ids=ids_arr,
        )
        print(f"done 2x2 L*={L_star} {time.time() - t0:.0f}s -> {out_path}, {a2_path}")

    elif args.mode == "branches":
        rows = [json.loads(l) for l in open(args.branches)]
        res_v, da_v, dm_v, mlp_v, head_v = [], [], [], [], []
        self_share_v, ntok_v = [], []

        for i, r in enumerate(rows):
            msgs = r.get("messages_fit") or r["messages"]
            ids = tok.encode(chat_text(tok, msgs, add_gen=True), add_special_tokens=False)
            ntok_v.append(len(ids))
            res_l, da_l, dm_l, mlp_l, head_l, attn_row = run_decision_token(
                model, rec, ids, device, chunk=args.chunk
            )
            smask = self_token_mask(tok, ids)
            # attn_row: [L, H, T] -> self-token attention share per layer x head: [L, H]
            share = attn_row[:, :, smask].sum(axis=-1) if smask.any() else np.zeros(attn_row.shape[:2], dtype=np.float32)
            res_v.append(res_l.astype(np.float32))
            da_v.append(da_l.astype(np.float32))
            dm_v.append(dm_l.astype(np.float32))
            mlp_v.append(mlp_l)
            head_v.append(head_l)
            self_share_v.append(share.astype(np.float32))
            if i % 10 == 0:
                print(f"branches {i}/{len(rows)} ntok={len(ids)} {time.time() - t0:.0f}s", flush=True)

        ids_arr = np.array([r["id"] for r in rows])
        np.savez(out_path, last=np.stack(res_v), ntok=np.array(ntok_v), ids=ids_arr)
        np.savez(
            a2_path,
            delta_attn_last=np.stack(da_v),
            delta_mlp_last=np.stack(dm_v),
            mlp_act_last=np.stack(mlp_v),
            head_in_last=np.stack(head_v),
            self_attn_share=np.stack(self_share_v),
            ntok=np.array(ntok_v),
            ids=ids_arr,
        )
        print(f"done branches {time.time() - t0:.0f}s -> {out_path}, {a2_path}")


if __name__ == "__main__":
    main()
