#!/usr/bin/env python3
"""
latency_dry_run.py
──────────────────
Measures Moshi LM inference latency with the Temporal Transformer swapped
out for Helium-1-preview-2b weights, without any retraining.

Architecture change
  Original : 32 layers × dim=4096 × 32 heads × MLP≈11264  (7B)
  Helium   : 24 layers × dim=2560 × 20 heads × MLP= 7040  (2B, actual config.json)

Dimension bridge (random-initialised, bf16)
  in_proj  : Linear(4096 → 2560, no bias)   [before Helium transformer]
  out_proj : Linear(2560 → 4096, no bias)   [after  Helium transformer]

Everything else (Mimi, Depth Transformer, streaming loop, CUDA graphs,
depformer_in projections, out_norm, text_linear) is unchanged.

Usage
  ./run.sh --dry-run                    # load actual Helium weights
  python latency_dry_run.py             # same
  python latency_dry_run.py --random    # skip download, use random weights
"""

import argparse
import concurrent.futures
import logging
import os
import sys
import time

# ── Point HuggingFace at the on-disk model cache on /ssd ─────────────────────
# The Moshi weights (~15 GB) are already stored under omna-0/models/ in the
# standard HF hub layout (models--kyutai--moshika-pytorch-bf16/…).
# Without this, hf_hub_download falls back to ~/.cache/huggingface/hub/ which
# is empty on this machine, triggering a full re-download.
_SSD_MODELS = os.path.normpath(
    os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "models")
)
if os.path.isdir(_SSD_MODELS):
    os.environ.setdefault("HUGGINGFACE_HUB_CACHE", _SSD_MODELS)
# ─────────────────────────────────────────────────────────────────────────────

import torch
import torch.nn as nn

# ── Match server.py's torch.compile thread count ─────────────────────────────
try:
    import torch._inductor.config as _ind
    _ind.compile_threads = 1
except Exception:
    pass

log = logging.getLogger("dry_run")
logging.basicConfig(
    format="%(asctime)s %(levelname)-8s %(message)s",
    datefmt="%H:%M:%S",
    level=logging.INFO,
    stream=sys.stdout,
)

# ── Config ────────────────────────────────────────────────────────────────────
DEVICE = "cuda"
HF_MOSHI_REPO = "kyutai/moshika-pytorch-bf16"
HF_HELIUM_REPO = "kyutai/helium-1-2b"
CONTEXT = 1024           # KV-cache context window (tokens), same as server.py default

# kyutai/helium-1-2b config.json (the final, non-preview release)
H_DIM      = 2048        # hidden_size
H_LAYERS   = 28          # num_hidden_layers
H_HEADS    = 16          # num_attention_heads
H_KV_HEADS = 8           # num_key_value_heads  (GQA: kv_repeat = H_HEADS // H_KV_HEADS = 2)
H_KV_REPEAT = H_HEADS // H_KV_HEADS  # = 2
H_MLP      = 8192        # intermediate_size (actual SwiGLU hidden in Moshi)
H_HEAD_DIM = H_DIM // H_HEADS   # = 128

# Moshi's make_gating computes: hidden = (2 * dim_feedforward) // 3
# So to get hidden_actual = H_MLP = 8192 we must pass:
#   dim_feedforward = H_MLP * 3 // 2 = 12288
# Verify: (2 * 12288) // 3 = 8192 ✓
H_DIM_FF   = H_MLP * 3 // 2     # = 12288  (passed to StreamingTransformer)

MOSHI_DIM  = 4096        # Moshi 7B temporal transformer dim

# Helium model.safetensors cache location (alongside other models)
_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
_MODELS_DIR = os.path.join(os.path.dirname(os.path.dirname(_SCRIPT_DIR)), "models")
HELIUM_CACHE_DIR = os.path.join(_MODELS_DIR, "helium-1-2b")


# ── HeliumWrapper ─────────────────────────────────────────────────────────────
class _HeliumWrapper(nn.Module):
    """Wraps a Helium-sized StreamingTransformer so it fits the 4096-dim
    interface expected by LMModel.

    forward(x, cross_attention_src=None) → x
      [B, T, 4096] → in_proj → [B, T, 2048] → helium → [B, T, 2048]
                   → out_proj → [B, T, 4096]

    cross_attention_src is accepted but ignored (Helium is decoder-only).
    """

    def __init__(
        self,
        helium_transformer,
        in_proj: nn.Linear,
        out_proj: nn.Linear,
    ):
        super().__init__()
        self.in_proj = in_proj                # Linear(MOSHI_DIM → H_DIM)
        self.helium_transformer = helium_transformer   # StreamingTransformer
        self.out_proj = out_proj              # Linear(H_DIM → MOSHI_DIM)

    def forward(self, x: torch.Tensor, cross_attention_src=None) -> torch.Tensor:
        x = self.in_proj(x)                  # [B, T, 4096] → [B, T, 2048]
        x = self.helium_transformer(x)       # [B, T, 2048] → [B, T, 2048]
        x = self.out_proj(x)                 # [B, T, 2048] → [B, T, 4096]
        return x


# ── Build Helium-sized StreamingTransformer ───────────────────────────────────
def _build_helium_transformer(device, dtype):
    """Create a Moshi StreamingTransformer with Helium-1-2B's exact dimensions."""
    from moshi.modules.transformer import StreamingTransformer
    return StreamingTransformer(
        d_model=H_DIM,
        num_heads=H_HEADS,
        num_layers=H_LAYERS,
        dim_feedforward=H_DIM_FF,   # make_gating will set hidden=(2*H_DIM_FF)//3 = H_MLP=8192
        causal=True,
        context=CONTEXT,
        positional_embedding="rope",
        max_period=10_000,
        norm="rms_norm_f32",
        gating="silu",
        layer_scale=None,
        kv_repeat=H_KV_REPEAT,      # GQA: 2 query heads share each KV head
        device=device,
        dtype=dtype,
    )


# ── Load Helium weights into a Moshi StreamingTransformer ────────────────────
def _load_helium_weights(transformer, dtype: torch.dtype) -> None:
    """Download kyutai/helium-1-2b model.safetensors (once, cached),
    then copy per-layer weights into the Moshi StreamingTransformer.

    kyutai/helium-1-2b uses GQA: 16 query heads, 8 KV heads (kv_repeat=2).

    Weight key mapping (HF → Moshi)
    ─────────────────────────────────────────────────────────────────────
    HF key                                   shape          Moshi attribute
    model.layers.i.self_attn.q_proj.weight   [2048, 2048]  \
    model.layers.i.self_attn.k_proj.weight   [1024, 2048]   > cat dim=0 →
    model.layers.i.self_attn.v_proj.weight   [1024, 2048]  /  in_projs[0].weight [4096, 2048]
    model.layers.i.self_attn.o_proj.weight   [2048, 2048]     out_projs[0].weight
    model.layers.i.mlp.gate_proj.weight      [8192, 2048]  \
    model.layers.i.mlp.up_proj.weight        [8192, 2048]   > cat dim=0 →
                                                           /  gating.linear_in.weight [16384, 2048]
    model.layers.i.mlp.down_proj.weight      [2048, 8192]     gating.linear_out.weight
    model.layers.i.input_layernorm.weight    [2048]           norm1.alpha (reshaped [1,1,2048])
    model.layers.i.post_attention_layernorm.weight [2048]     norm2.alpha
    """
    from huggingface_hub import hf_hub_download
    from safetensors.torch import load_file

    log.info("Downloading Helium-1-2B weights (~4.4 GB, one-time) …")
    os.makedirs(HELIUM_CACHE_DIR, exist_ok=True)
    sf_path = hf_hub_download(
        repo_id=HF_HELIUM_REPO,
        filename="model.safetensors",
        local_dir=HELIUM_CACHE_DIR,
    )
    log.info("Loading safetensors: %s", sf_path)

    # Load to CPU to avoid doubling VRAM during the copy phase.
    hf_w = load_file(sf_path, device="cpu")

    # Auto-detect key prefix ("model." vs. bare layer names).
    prefix = "model." if any(k.startswith("model.layers.") for k in hf_w) else ""
    sample = [k for k in hf_w if f"{prefix}layers.0." in k]
    log.info("Helium layer-0 weight keys (sample): %s", sample[:8])

    for li, layer in enumerate(transformer.layers):
        p = f"{prefix}layers.{li}."

        # ── Attention (GQA: 16 Q-heads, 8 KV-heads) ──────────────────────────
        q = hf_w[p + "self_attn.q_proj.weight"].to(dtype)   # [2048, 2048]  (16h × 128d)
        k = hf_w[p + "self_attn.k_proj.weight"].to(dtype)   # [1024, 2048]  ( 8h × 128d)
        v = hf_w[p + "self_attn.v_proj.weight"].to(dtype)   # [1024, 2048]  ( 8h × 128d)
        # Moshi in_projs[0].weight layout: [Q_rows | K_rows | V_rows] → [4096, 2048]
        layer.self_attn.in_projs[0].weight.data.copy_(
            torch.cat([q, k, v], dim=0)                      # [4096, 2048]
        )
        layer.self_attn.out_projs[0].weight.data.copy_(
            hf_w[p + "self_attn.o_proj.weight"].to(dtype)    # [2048, 2048]
        )

        # ── FFN (SwiGLU) ─────────────────────────────────────────────────────
        # Moshi forward: out = linear_out(linear_in(x)[:gate] * act(linear_in(x)[up]))
        # Helium forward: hidden = act(gate_proj(x)) * up_proj(x)
        # Semantic difference (which branch is gated) doesn't affect timing.
        #
        # Shape verification:
        #   Helium gate_proj/up_proj: [H_MLP, H_DIM] = [8192, 2048]
        #   Moshi linear_in.weight:  [2*H_MLP, H_DIM] = [16384, 2048]  ✓
        #   Helium down_proj:        [H_DIM, H_MLP] = [2048, 8192]
        #   Moshi linear_out.weight: [H_DIM, H_MLP] = [2048, 8192]     ✓
        gate = hf_w[p + "mlp.gate_proj.weight"].to(dtype)   # [8192, 2048]
        up   = hf_w[p + "mlp.up_proj.weight"].to(dtype)     # [8192, 2048]
        layer.gating.linear_in.weight.data.copy_(
            torch.cat([gate, up], dim=0)                     # [16384, 2048]
        )
        layer.gating.linear_out.weight.data.copy_(
            hf_w[p + "mlp.down_proj.weight"].to(dtype)       # [2048, 8192]
        )

        # ── LayerNorms ───────────────────────────────────────────────────────
        # Helium norm: weight shape [H_DIM]
        # Moshi RMSNorm: alpha shape [1, 1, H_DIM]
        norm1_w = hf_w[p + "input_layernorm.weight"].to(torch.float32)
        norm2_w = hf_w[p + "post_attention_layernorm.weight"].to(torch.float32)
        layer.norm1.alpha.data.copy_(norm1_w.view(1, 1, -1))
        layer.norm2.alpha.data.copy_(norm2_w.view(1, 1, -1))

    log.info("Mapped weights for all %d layers.", len(transformer.layers))
    del hf_w
    torch.cuda.empty_cache()


# ── Main ──────────────────────────────────────────────────────────────────────
def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--random", action="store_true",
        help="Skip Helium weight download; use random weights (same timing, faster startup).",
    )
    parser.add_argument(
        "--context", type=int, default=CONTEXT,
        help=f"KV-cache context window in tokens (default: {CONTEXT}).",
    )
    args = parser.parse_args()
    ctx = args.context

    from moshi.models import loaders, LMGen
    from moshi.modules.transformer import StreamingMultiheadAttention

    device = torch.device(DEVICE)

    log.info("═" * 68)
    log.info("Latency Dry Run — Helium-1-2B Temporal Transformer on Moshi")
    log.info("═" * 68)
    log.info("  Helium arch : %d layers × dim=%d × %d Q-heads / %d KV-heads × MLP=%d",
             H_LAYERS, H_DIM, H_HEADS, H_KV_HEADS, H_MLP)
    log.info("  Projections : in [%d→%d]  out [%d→%d]  (random init)",
             MOSHI_DIM, H_DIM, H_DIM, MOSHI_DIM)
    log.info("  Context     : %d tokens", ctx)
    log.info("  Weights     : %s", "random (--random flag)" if args.random else HF_HELIUM_REPO)

    # ── 1. Load Mimi + Moshi LM ───────────────────────────────────────────────
    log.info("─" * 68)
    log.info("Loading Mimi codec …")
    checkpoint_info = loaders.CheckpointInfo.from_hf_repo(HF_MOSHI_REPO)
    mimi = checkpoint_info.get_mimi(device=device)
    text_tokenizer = checkpoint_info.get_text_tokenizer()
    log.info("Mimi loaded.")

    log.info("Loading Moshi LM (7B BF16) …")
    lm = checkpoint_info.get_moshi(device=device, dtype=torch.bfloat16)
    vram_after_lm = torch.cuda.memory_allocated()
    log.info("Moshi LM loaded.  VRAM: %.2f GB", vram_after_lm / 1e9)

    # ── 2. Build Helium StreamingTransformer (dim=2560, 24 layers) ────────────
    log.info("─" * 68)
    log.info("Building Helium StreamingTransformer …")
    helium_t = _build_helium_transformer(device=device, dtype=torch.bfloat16)

    # ── 3. Load or randomise Helium weights ───────────────────────────────────
    if args.random:
        log.info("Using random weights (--random flag set).")
    else:
        _load_helium_weights(helium_t, dtype=torch.bfloat16)

    # ── 4. Build projections (random, bf16) ───────────────────────────────────
    in_proj = nn.Linear(MOSHI_DIM, H_DIM, bias=False,
                        device=device, dtype=torch.bfloat16)
    out_proj = nn.Linear(H_DIM, MOSHI_DIM, bias=False,
                         device=device, dtype=torch.bfloat16)
    nn.init.xavier_uniform_(in_proj.weight)
    nn.init.xavier_uniform_(out_proj.weight)

    wrapper = _HeliumWrapper(helium_t, in_proj, out_proj)

    # ── 5. Swap out lm.transformer ────────────────────────────────────────────
    log.info("─" * 68)
    log.info("Swapping lm.transformer: 7B (32L×4096d) → HeliumWrapper (28L×%dd) …", H_DIM)
    vram_pre_swap = torch.cuda.memory_allocated()

    # Capture old reference so we can explicitly free it after the swap.
    old_transformer = lm.transformer
    # nn.Module.__setattr__ unregisters old module from _modules and registers new one.
    lm.transformer = wrapper
    # Now free the 7B transformer weights (~8–9 GB freed).
    del old_transformer
    torch.cuda.empty_cache()

    vram_post_swap = torch.cuda.memory_allocated()
    log.info("VRAM after swap: %.2f GB  (delta: %+.2f GB)",
             vram_post_swap / 1e9,
             (vram_post_swap - vram_pre_swap) / 1e9)

    # ── 6. Patch KV-cache context window on Helium attention layers ───────────
    patched = 0
    for m in lm.modules():
        if isinstance(m, StreamingMultiheadAttention) and (
            m.context is None or m.context >= 500
        ):
            m.context = ctx
            patched += 1
    log.info("Patched context=%d on %d attention layers.", ctx, patched)

    # ── 7. Build LMGen (BEFORE streaming_forever) ─────────────────────────────
    # lm._cached_children is None here — streaming traversal will use the
    # new wrapper when streaming_forever() is called below.
    condition_tensors: dict = {}
    lm_gen = LMGen(
        lm,
        cfg_coef=1.0,
        condition_tensors=condition_tensors,
        **checkpoint_info.lm_gen_config,
    )
    log.info("LMGen created.")

    frame_size = int(mimi.sample_rate / mimi.frame_rate)
    frame_budget_ms = frame_size / mimi.sample_rate * 1000
    log.info("Frame budget: %.1f ms (frame_size=%d @ %d Hz)",
             frame_budget_ms, frame_size, int(mimi.sample_rate))

    # ── 8. Inference executor (single worker = single CUDA stream) ────────────
    executor = concurrent.futures.ThreadPoolExecutor(
        max_workers=1, thread_name_prefix="dry-run-infer"
    )

    # ── 9. Enter streaming mode ───────────────────────────────────────────────
    mimi.streaming_forever(1)
    lm_gen.streaming_forever(1)   # initialises streaming state for Helium layers

    n_needed = lm.num_codebooks - lm.dep_q - 1
    dummy = torch.zeros(1, n_needed, 1, dtype=torch.long, device=device)

    # ── 10. Warmup: 8 passes (mirrors server.py) ──────────────────────────────
    log.info("─" * 68)
    log.info("Warming up (8 passes — pass 2 = CUDA graph capture) …")
    cuda_graph_ok = [False]
    warmup_times: list[float] = []

    def _warmup() -> None:
        for i in range(8):
            t0 = time.perf_counter()
            lm_gen._step(dummy)
            torch.cuda.synchronize()
            dt = (time.perf_counter() - t0) * 1e3
            warmup_times.append(dt)
            state = lm_gen._streaming_state
            if state is not None and state.graphed_main._graph is not None:
                if not cuda_graph_ok[0]:
                    cuda_graph_ok[0] = True
            note = {0: " ← eager", 1: " ← CUDA graph capture"}.get(i, " ← graph replay")
            log.info("  Warmup %d/8: %7.1f ms%s", i + 1, dt, note)

    executor.submit(_warmup).result()

    if cuda_graph_ok[0]:
        log.info("CUDA graph: captured successfully.")
    else:
        log.warning("CUDA graph: NOT captured — running in eager mode (slower).")

    # ── 11. Measurement: steps 1-30, report steps 10-30 ───────────────────────
    log.info("─" * 68)
    log.info("Measuring LM step latency (steps 1–30, reporting steps 10–30) …")
    all_times: list[float] = []

    def _measure() -> None:
        for step in range(1, 31):
            t0 = time.perf_counter()
            lm_gen._step(dummy)
            torch.cuda.synchronize()
            dt = (time.perf_counter() - t0) * 1e3
            all_times.append(dt)
            log.info("  step %2d: %.2f ms%s",
                     step, dt, "  ← measuring" if step >= 10 else "")

    executor.submit(_measure).result()

    stable = all_times[9:]   # steps 10-30 (0-indexed: [9..29])
    avg_ms = sum(stable) / len(stable)
    min_ms = min(stable)
    max_ms = max(stable)

    vram_cur   = torch.cuda.memory_allocated()   / 1e9
    vram_peak  = torch.cuda.max_memory_allocated() / 1e9

    target_ms = 80.0
    pass_fail = "✓ PASS" if avg_ms < target_ms else "✗ FAIL"
    rtf = avg_ms / frame_budget_ms

    # ── 12. Summary ───────────────────────────────────────────────────────────
    log.info("")
    log.info("═" * 68)
    log.info("RESULTS")
    log.info("═" * 68)
    log.info("  Hardware        : Jetson AGX Orin 64 GB (sm_87, 16 SM, 132 GB/s)")
    log.info("  Model           : Helium-1-2B temporal + Moshi Depth Transformer")
    log.info("  Checkpoint      : %s", HF_HELIUM_REPO)
    log.info("  Architecture    : %d layers × dim=%d × %d Q-heads / %d KV-heads (GQA) × MLP=%d",
             H_LAYERS, H_DIM, H_HEADS, H_KV_HEADS, H_MLP)
    log.info("  Projections     : in [%d→%d]  out [%d→%d]  (random init)",
             MOSHI_DIM, H_DIM, H_DIM, MOSHI_DIM)
    log.info("  Context window  : %d tokens", ctx)
    log.info("  CUDA graph      : %s",
             "captured ✓" if cuda_graph_ok[0] else "NOT captured — eager mode ✗")
    log.info("  ──────────────────────────────────────────────────────────────")
    log.info("  Stable LM step  (steps 10–30, n=%d):", len(stable))
    log.info("    avg = %.2f ms", avg_ms)
    log.info("    min = %.2f ms", min_ms)
    log.info("    max = %.2f ms", max_ms)
    log.info("  VRAM current    : %.2f GB", vram_cur)
    log.info("  VRAM peak       : %.2f GB", vram_peak)
    log.info("  ──────────────────────────────────────────────────────────────")
    log.info("  Target < %.0f ms  : %s  (avg = %.2f ms)", target_ms, pass_fail, avg_ms)
    log.info("  RTF (est.)      : %.2f  (frame_budget = %.1f ms)",
             rtf, frame_budget_ms)
    log.info("")
    log.info("  Theoretical weight-BW breakdown (@ 132 GB/s effective):")
    # Attention GQA: Q=[H_DIM, H_DIM], K=[H_DIM/kv_repeat, H_DIM], V=[H_DIM/kv_repeat, H_DIM], O=[H_DIM, H_DIM]
    _kv_dim = H_DIM * H_KV_HEADS // H_HEADS  # = 1024
    attn_mb_layer = (H_DIM * H_DIM + 2 * _kv_dim * H_DIM + H_DIM * H_DIM) * 2 / 1e6
    # FFN: linear_in = [2*H_MLP, H_DIM], linear_out = [H_DIM, H_MLP]
    ffn_mb_layer  = (2 * H_MLP * H_DIM + H_DIM * H_MLP) * 2 / 1e6
    # Projections: in_proj + out_proj
    proj_mb       = (MOSHI_DIM * H_DIM + H_DIM * MOSHI_DIM) * 2 / 1e6
    bw = 132.0
    log.info("    Attn/layer=%.0f MB (Q+KV+O, GQA) × %d = %.0f MB → %.1f ms",
             attn_mb_layer, H_LAYERS, attn_mb_layer * H_LAYERS,
             attn_mb_layer * H_LAYERS / bw)
    log.info("    FFN /layer=%.0f MB × %d = %.0f MB → %.1f ms",
             ffn_mb_layer, H_LAYERS, ffn_mb_layer * H_LAYERS,
             ffn_mb_layer * H_LAYERS / bw)
    log.info("    Projections   = %.0f MB → %.1f ms", proj_mb, proj_mb / bw)
    total_bw_ms = (attn_mb_layer * H_LAYERS + ffn_mb_layer * H_LAYERS + proj_mb) / bw
    log.info("    Total BW-limit: %.1f ms  (observed avg = %.2f ms)", total_bw_ms, avg_ms)
    log.info("═" * 68)

    executor.shutdown(wait=False)


if __name__ == "__main__":
    main()
