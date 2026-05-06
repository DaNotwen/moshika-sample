"""
Moshi Test App - Custom WebSocket Server
Wraps the Moshi model with a simplified binary protocol over WebSocket.

Protocol (binary messages):
  Client → Server:
    0x01 + float32_pcm_bytes  : raw PCM audio chunk (24kHz, mono, float32)
    0xFF                      : disconnect request

  Server → Client:
    0x00                      : handshake / ready signal
    0x01 + float32_pcm_bytes  : Moshi audio output (24kHz, mono, float32)
    0x02 + utf8_text          : Moshi text token
    0x03 + utf8_json          : status / info message (loading, error, etc.)
"""

import argparse
import asyncio
import collections
import concurrent.futures
import json
import logging
import os
import struct
import threading
import time
from pathlib import Path

import numpy as np
import torch
from aiohttp import web

# Force TorchInductor to compile CUDA kernels synchronously in the same process.
# By default, AsyncCompile spawns ProcessPoolExecutor workers via Python "spawn",
# which requires pickling task data.  On Jetson (and any system where CUDA has
# already been initialised before the first torch.compile call), _thread.RLock
# objects embedded in CUDA / PyTorch global state are not picklable, causing:
#   TypeError: cannot pickle '_thread.RLock' object
# Setting compile_threads=1 serialises all kernel compilation in-process, fully
# avoiding the pickle step while keeping torch.compile / graph captures active.
import torch._inductor.config as _ind_cfg
_ind_cfg.compile_threads = 1

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)
log = logging.getLogger(__name__)

# Store all HuggingFace model files alongside the other models in the project,
# rather than in the default ~/.cache/huggingface location.
# Must be set before huggingface_hub is imported (which happens inside _load_model_sync).
_MODELS_DIR = Path(__file__).resolve().parents[2] / "models"
_MODELS_DIR.mkdir(exist_ok=True)
os.environ.setdefault("HUGGINGFACE_HUB_CACHE", str(_MODELS_DIR))

HF_REPO = "kyutai/moshika-pytorch-bf16"


class _PerfTracker:
    """Lightweight per-frame inference performance tracker.

    Metrics tracked (all in milliseconds unless noted):
      encode_ms  – Mimi encode (mic audio → discrete codebook tokens)
      lm_ms      – LM forward steps (all codebook steps summed)
      decode_ms  – Mimi decode (codebook tokens → output PCM)
      total_ms   – wall time of the full _infer() call
      rtf        – real-time factor = total_ms / frame_budget_ms
                   RTF < 1.0 = faster than real-time ✓
                   RTF > 1.0 = slower than real-time  ✗ (causes audio cuts)

    A WARNING is emitted immediately for frames where RTF > 1.5.
    A periodic INFO summary is printed every REPORT_EVERY frames.
    """

    REPORT_EVERY = 50   # frames ≈ 4 s at 80 ms/frame
    WARN_RTF = 1.5      # warn immediately above this RTF
    WINDOW = 200        # rolling window size for stats

    def __init__(self, frame_budget_ms: float):
        self.budget = frame_budget_ms
        self.frame_count = 0
        self._enc  = collections.deque(maxlen=self.WINDOW)
        self._lm   = collections.deque(maxlen=self.WINDOW)
        self._dec  = collections.deque(maxlen=self.WINDOW)
        self._tot  = collections.deque(maxlen=self.WINDOW)
        self._session_start = time.perf_counter()

    def record(self, encode_ms: float, lm_ms: float, decode_ms: float, total_ms: float):
        self.frame_count += 1
        self._enc.append(encode_ms)
        self._lm.append(lm_ms)
        self._dec.append(decode_ms)
        self._tot.append(total_ms)

        rtf = total_ms / self.budget
        if rtf > self.WARN_RTF:
            log.warning(
                "SLOW FRAME #%d: encode=%.1f lm=%.1f dec=%.1f TOTAL=%.1f ms  "
                "RTF=%.2f (budget=%.0f ms)",
                self.frame_count, encode_ms, lm_ms, decode_ms, total_ms,
                rtf, self.budget,
            )

        if self.frame_count % self.REPORT_EVERY == 0:
            self._report()

    def _pct(self, data: collections.deque, p: float) -> float:
        s = sorted(data)
        if not s:
            return 0.0
        idx = max(0, min(int(len(s) * p / 100), len(s) - 1))
        return s[idx]

    def _report(self):
        if not self._tot:
            return
        elapsed = time.perf_counter() - self._session_start

        def _avg(d):
            return sum(d) / len(d) if d else 0.0

        avg_enc  = _avg(self._enc)
        avg_lm   = _avg(self._lm)
        avg_dec  = _avg(self._dec)
        avg_tot  = _avg(self._tot)
        p95_tot  = self._pct(self._tot, 95)
        worst    = max(self._tot)
        avg_rtf  = avg_tot / self.budget
        status   = "OK  real-time" if avg_rtf <= 1.0 else f"OVER-BUDGET  {avg_rtf:.2f}x"

        log.info(
            "\n"
            "  ┌─ Inference perf [frames %d-%d  elapsed=%.0fs] ──────────┐\n"
            "  │  encode  avg=%6.1f ms  p95=%6.1f ms                     │\n"
            "  │  lm_step avg=%6.1f ms  p95=%6.1f ms                     │\n"
            "  │  decode  avg=%6.1f ms  p95=%6.1f ms                     │\n"
            "  │  TOTAL   avg=%6.1f ms  p95=%6.1f ms  worst=%6.1f ms    │\n"
            "  │  RTF     avg=%.3f   budget=%.0f ms   %s  │\n"
            "  └──────────────────────────────────────────────────────────┘",
            max(1, self.frame_count - self.REPORT_EVERY + 1), self.frame_count,
            elapsed,
            avg_enc,  self._pct(self._enc, 95),
            avg_lm,   self._pct(self._lm,  95),
            avg_dec,  self._pct(self._dec, 95),
            avg_tot,  p95_tot, worst,
            avg_rtf, self.budget, status,
        )


class MoshiServer:
    def __init__(self, device: str = "cuda", hf_repo: str = HF_REPO, context: int = 1024):
        self.device = device
        self.hf_repo = hf_repo
        self.context = context
        self.state: "ServerState | None" = None
        self.loading = False
        self.load_error: str | None = None
        self.lock = asyncio.Lock()

    async def load_model(self):
        """Load and compile the model on a dedicated background thread.

        A plain threading.Thread (not a ThreadPoolExecutor worker) is required so
        that torch.compile / TorchInductor can spawn its own child processes for
        compilation without hitting unpicklable _thread.RLock objects that are
        embedded in ThreadPoolExecutor worker state.
        """
        if self.state is not None or self.loading:
            return
        self.loading = True
        _done = threading.Event()
        _error: list = [None]

        def _target():
            try:
                self._load_model_sync()
            except Exception as exc:  # noqa: BLE001
                log.exception("Failed to load model")
                _error[0] = exc
            finally:
                _done.set()

        threading.Thread(target=_target, daemon=True, name="moshi-loader").start()
        try:
            while not _done.is_set():
                await asyncio.sleep(0.5)
            if _error[0] is not None:
                self.load_error = str(_error[0])
        finally:
            self.loading = False

    def _load_model_sync(self):
        from huggingface_hub import hf_hub_download
        from moshi.models import loaders, LMGen

        log.info("Downloading / loading Mimi codec …")
        checkpoint_info = loaders.CheckpointInfo.from_hf_repo(self.hf_repo)
        mimi = checkpoint_info.get_mimi(device=self.device)
        log.info("Mimi loaded.")

        text_tokenizer = checkpoint_info.get_text_tokenizer()

        log.info("Loading Moshi LM …")
        # INT8/q8 checkpoints store weight-only quantised tensors; forcing a float
        # dtype would upcast them and cancel the INT8 benefit.  Pass dtype=None so
        # the checkpoint determines its own storage layout.  For BF16 repos we keep
        # bfloat16 explicitly.
        _repo_lower = self.hf_repo.lower()
        lm_dtype = None if ("q8" in _repo_lower or "q4" in _repo_lower) else torch.bfloat16
        lm = checkpoint_info.get_moshi(device=self.device, dtype=lm_dtype)
        log.info("Moshi LM loaded (dtype=%s).", lm_dtype)

        # Inline get_condition_tensors to avoid importing moshi.run_inference,
        # which has a hard top-level `import sphn` that can't be built on Jetson.
        # For Moshika (and all non-hibiki models) condition_tensors is simply {}.
        condition_tensors: dict = {}
        if lm.condition_provider is not None and lm.condition_provider.conditioners:
            from moshi.models.lm import ConditionAttributes
            conditions = [ConditionAttributes(text={"description": "very_good"}, tensor={})
                          for _ in range(1)]
            condition_tensors = lm.condition_provider.prepare_and_provide(conditions)
        lm_gen = LMGen(
            lm,
            cfg_coef=1.0,
            condition_tensors=condition_tensors,
            **checkpoint_info.lm_gen_config,
        )

        frame_size = int(mimi.sample_rate / mimi.frame_rate)
        frame_budget_ms = frame_size / mimi.sample_rate * 1000

        # ── Reduce KV-cache context window ────────────────────────────────────
        # The default context=3000 means every attention layer reads 1.57 GB of
        # KV-cache data per step at 132 GB/s ≈ 12 ms.  Shrinking to context=1024
        # (≈82 s of audio at 80 ms/frame) cuts that to 0.54 GB ≈ 4 ms, saving
        # ~8 ms per step.  We patch only the main transformer layers (those with
        # context≥500) to avoid touching the depformer, whose much smaller context
        # window governs intra-frame codebook steps, not conversational history.
        from moshi.modules.transformer import StreamingMultiheadAttention
        patched = 0
        for m in lm.modules():
            if isinstance(m, StreamingMultiheadAttention) and (
                m.context is None or m.context >= 500
            ):
                m.context = self.context
                patched += 1
        kv_saved_ms = (3000 - self.context) * 32 * 2 * 32 * 128 * 2 / 1e9 / 132 * 1000
        log.info(
            "KV-cache context: %d tokens on %d layers "
            "(≈%.0f s audio history, ~%.0f ms/step saved vs default 3000).",
            self.context, patched,
            self.context * frame_budget_ms / 1000,
            kv_saved_ms,
        )

        # ── Create the inference executor BEFORE warmup ────────────────────────
        # Moshi's CUDAGraphed wrapper captures a cuda.CUDAGraph on whichever
        # CUDA stream is current at capture time (pass 2 after warmup_steps=1).
        # reset_streaming() creates a brand-new CUDAGraphed (warmup_steps=1),
        # so the graph from _load_model_sync warmup is discarded; re-capture
        # happens on frame 2 of the first user session.  By running ALL warmup
        # passes through the same single-worker executor we ensure:
        #   • The re-capture after reset_streaming() also happens on this
        #     executor thread (same CUDA stream as every future inference call).
        #   • torch.compile sees the same thread context for all graph traces.
        infer_executor = concurrent.futures.ThreadPoolExecutor(
            max_workers=1, thread_name_prefix="moshi-infer"
        )

        log.info(
            "Warming up on inference thread — 8 passes "
            "(pass 1 = eager, pass 2 = CUDA graph capture, passes 3-8 = graph replay) …"
        )
        mimi.streaming_forever(1)
        lm_gen.streaming_forever(1)

        _device = self.device

        def _warmup():
            """Run 8 warmup passes on the executor thread.

            Pass timings to watch for:
              pass 1 : eager run (CUDAGraphed warmup_steps=1 → decrements to 0)
              pass 2 : slower — CUDA graph capture + first replay
              passes 3-8 : should be stable graph-replay latency
            If passes 3-8 are NOT faster than pass 1, CUDA graphs provide no
            benefit here (kernel execution time dominates launch overhead) — but
            at least graph capture is now correctly pinned to the right stream.
            """
            with torch.no_grad():
                for pass_i in range(8):
                    t0 = time.perf_counter()
                    chunk = torch.zeros(
                        1, 1, frame_size, dtype=torch.float32, device=_device
                    )
                    codes = mimi.encode(chunk)
                    for c in range(codes.shape[-1]):
                        tokens = lm_gen.step(codes[:, :, c: c + 1])
                        if tokens is not None:
                            mimi.decode(tokens[:, 1:])
                    if _device == "cuda":
                        torch.cuda.synchronize()
                    elapsed_ms = (time.perf_counter() - t0) * 1000
                    note = {
                        0: " ← eager",
                        1: " ← CUDA graph capture",
                    }.get(pass_i, " ← graph replay")
                    log.info(
                        "  Warmup pass %d/8: %7.1f ms%s",
                        pass_i + 1, elapsed_ms, note,
                    )

        # Block until all warmup passes complete on the executor thread.
        infer_executor.submit(_warmup).result()

        # ── Layer-timing profile ──────────────────────────────────────────────
        # Runs a dedicated profiling pass (6 steps, CUDA graphs disabled) so
        # Python methods execute and CUDA events can bracket each sub-layer
        # call.  Reports once at startup to quantify attn vs FFN dominance.
        # The profiling streaming context is torn down before normal use.
        def _run_layer_profile():
            from moshi.utils.compile import no_cuda_graph as _no_cuda_graph
            from moshi.modules.transformer import StreamingTransformerLayer  # noqa

            _PROF_LAYERS = [0, 16]
            _sa_ms: dict[int, list] = {li: [] for li in _PROF_LAYERS}
            _ff_ms: dict[int, list] = {li: [] for li in _PROF_LAYERS}
            _total_ms: list[float] = []
            _cur_evts: dict[int, dict] = {li: {} for li in _PROF_LAYERS}

            def _sa_patch(orig, li):
                def _p(x):
                    e0 = torch.cuda.Event(enable_timing=True)
                    e1 = torch.cuda.Event(enable_timing=True)
                    e0.record()
                    result = orig(x)
                    e1.record()
                    _cur_evts[li]["sa"] = (e0, e1)
                    return result
                return _p

            def _ff_patch(orig, li):
                def _p(x):
                    e0 = torch.cuda.Event(enable_timing=True)
                    e1 = torch.cuda.Event(enable_timing=True)
                    e0.record()
                    result = orig(x)
                    e1.record()
                    _cur_evts[li]["ff"] = (e0, e1)
                    return result
                return _p

            _orig_sa: dict = {}
            _orig_ff: dict = {}
            for li in _PROF_LAYERS:
                _lay = lm_gen.lm_model.transformer.layers[li]
                _orig_sa[li] = _lay._sa_block
                _orig_ff[li] = _lay._ff_block
                _lay._sa_block = _sa_patch(_orig_sa[li], li)
                _lay._ff_block = _ff_patch(_orig_ff[li], li)

            _n_needed = lm_gen.lm_model.num_codebooks - lm_gen.lm_model.dep_q - 1
            _dummy = torch.zeros(1, _n_needed, 1, dtype=torch.long, device=self.device)

            try:
                with _no_cuda_graph():
                    # Streaming state is already live from the warmup setup above.
                    # Reset KV positions to 0 so profiling starts clean, then
                    # restore again afterwards for the first real session.
                    lm_gen.reset_streaming()
                    try:
                        for _si in range(6):
                            e0 = torch.cuda.Event(enable_timing=True)
                            e1 = torch.cuda.Event(enable_timing=True)
                            e0.record()
                            lm_gen._step(_dummy)
                            e1.record()
                            torch.cuda.synchronize()
                            if _si == 0:
                                continue  # skip first step (lazy-init overhead)
                            _total_ms.append(e0.elapsed_time(e1))
                            for li in _PROF_LAYERS:
                                if "sa" in _cur_evts[li]:
                                    _sa_ms[li].append(_cur_evts[li]["sa"][0].elapsed_time(_cur_evts[li]["sa"][1]))
                                    _ff_ms[li].append(_cur_evts[li]["ff"][0].elapsed_time(_cur_evts[li]["ff"][1]))
                    finally:
                        lm_gen.reset_streaming()  # leave KV at position 0 for first session
            finally:
                for li in _PROF_LAYERS:
                    _lay = lm_gen.lm_model.transformer.layers[li]
                    _lay._sa_block = _orig_sa[li]
                    _lay._ff_block = _orig_ff[li]

            def _avg(lst):
                return sum(lst) / len(lst) if lst else float("nan")

            # Weight byte costs from actual model tensors
            _l0 = lm_gen.lm_model.transformer.layers[0]
            _attn = _l0.self_attn
            _attn_in_w  = _attn.in_projs[0].weight   # QKV combined [3*H*D, D]
            _attn_out_w = _attn.out_projs[0].weight   # O proj        [D, D]
            _ff_in_w    = _l0.gating.linear_in.weight  # gate+up proj  [2*F, D]
            _ff_out_w   = _l0.gating.linear_out.weight # down proj     [D, F]
            _attn_mb = (_attn_in_w.numel() + _attn_out_w.numel()) * 2 / 1e6
            _ff_mb   = (_ff_in_w.numel()   + _ff_out_w.numel())   * 2 / 1e6
            _bw = 132  # GB/s effective (measured)
            _n_layers = 32

            log.info("━" * 68)
            log.info("LAYER TIMING PROFILE  (steps 2-6 avg, CUDA graphs disabled)")
            log.info("━" * 68)
            log.info(
                "  Weight shapes/layer:"
                "  Attn QKV%s + O%s = %.0f MB"
                "  |  FFN up/gate%s + down%s = %.0f MB",
                tuple(_attn_in_w.shape), tuple(_attn_out_w.shape), _attn_mb,
                tuple(_ff_in_w.shape),   tuple(_ff_out_w.shape),   _ff_mb,
            )
            log.info(
                "  Theoretical BW @ %d GB/s/layer: Attn=%.2f ms  FFN=%.2f ms"
                "  |  All %d layers: Attn≈%.0f ms  FFN≈%.0f ms",
                _bw, _attn_mb / _bw, _ff_mb / _bw,
                _n_layers, _attn_mb * _n_layers / _bw, _ff_mb * _n_layers / _bw,
            )
            log.info("  ─────────────────────────────────────────────────────────────")
            for li in _PROF_LAYERS:
                sa = _avg(_sa_ms[li])
                ff = _avg(_ff_ms[li])
                ratio = ff / sa if sa > 0 else float("nan")
                log.info(
                    "  Layer %2d:  _sa_block=%.2f ms  _ff_block=%.2f ms"
                    "  (ff/attn=%.1fx)",
                    li, sa, ff, ratio,
                )
            avg_total = _avg(_total_ms)
            est_attn32 = _avg(_sa_ms[0]) * _n_layers
            est_ff32   = _avg(_ff_ms[0]) * _n_layers
            est_other  = max(0.0, avg_total - est_attn32 - est_ff32)
            log.info("  ─────────────────────────────────────────────────────────────")
            log.info(
                "  Full step: total=%.1f ms"
                "  est_attn×%d=%.0f ms  est_ff×%d=%.0f ms  est_other=%.0f ms",
                avg_total,
                _n_layers, est_attn32,
                _n_layers, est_ff32,
                est_other,
            )
            log.info("━" * 68)

        log.info("Running layer-timing profile (CUDA graphs disabled, 6 steps) …")
        infer_executor.submit(_run_layer_profile).result()
        # ─────────────────────────────────────────────────────────────────────

        log.info(
            "Model ready!  Frame budget: %.1f ms (frame_size=%d @ %d Hz)",
            frame_budget_ms, frame_size, int(mimi.sample_rate),
        )
        self.state = _SessionFactory(
            mimi, text_tokenizer, lm_gen, frame_size, self.device,
            sample_rate=int(mimi.sample_rate),
            executor=infer_executor,
        )

    async def handle_ws(self, request: web.Request) -> web.WebSocketResponse:
        ws = web.WebSocketResponse()
        await ws.prepare(request)
        log.info("New WebSocket connection from %s", request.remote)

        # Wait for the model to load.
        if self.state is None:
            status = json.dumps({"type": "loading", "message": "Model is loading, please wait …"})
            await ws.send_bytes(b"\x03" + status.encode())
            while self.state is None and not self.load_error:
                await asyncio.sleep(0.5)
            if self.load_error:
                err = json.dumps({"type": "error", "message": self.load_error})
                await ws.send_bytes(b"\x03" + err.encode())
                await ws.close()
                return ws

        session = self.state.new_session()

        # Handshake
        ready = json.dumps({"type": "ready", "message": "Moshi is ready!"})
        await ws.send_bytes(b"\x03" + ready.encode())
        await ws.send_bytes(b"\x00")

        async with self.lock:
            try:
                await session.run(ws)
            except Exception:
                log.exception("Error during session")

        log.info("Connection closed.")
        return ws


class _SessionFactory:
    """Holds the loaded model and creates per-connection state wrappers."""

    def __init__(
        self,
        mimi,
        text_tokenizer,
        lm_gen,
        frame_size: int,
        device: str,
        sample_rate: int,
        executor: concurrent.futures.ThreadPoolExecutor,
    ):
        self.mimi = mimi
        self.text_tokenizer = text_tokenizer
        self.lm_gen = lm_gen
        self.frame_size = frame_size
        self.device = device
        self.sample_rate = sample_rate
        # Executor is created in _load_model_sync so warmup, CUDA graph capture,
        # and all inference share the same CUDA stream on the same thread.
        self.executor = executor

    def new_session(self) -> "_Session":
        return _Session(self)


class _Session:
    def __init__(self, factory: "_SessionFactory"):
        self.f = factory

    async def run(self, ws: web.WebSocketResponse):
        import aiohttp

        mimi = self.f.mimi
        lm_gen = self.f.lm_gen
        text_tokenizer = self.f.text_tokenizer
        frame_size = self.f.frame_size
        device = self.f.device
        sample_rate = self.f.sample_rate
        executor = self.f.executor
        loop = asyncio.get_running_loop()

        frame_budget_ms = frame_size / sample_rate * 1000
        perf = _PerfTracker(frame_budget_ms)
        log.info("Session started. Frame budget: %.1f ms", frame_budget_ms)

        # ── KV-cache debug (first 5 inference frames only) ────────────────────
        # Reads live streaming state from the first main-transformer attention
        # layer to confirm the ring buffer is actually capped at context tokens.
        _kv_debug_remaining = [5]  # mutable list so the closure can decrement it

        def _debug_kv_cache(step_index: int):
            if _kv_debug_remaining[0] <= 0:
                return
            try:
                attn = lm_gen.lm_model.transformer.layers[0].self_attn
                state = attn._streaming_state
                if state is None or state.kv_cache is None:
                    log.warning("[KV-DEBUG] No streaming state available yet.")
                    return
                kv = state.kv_cache
                # keys tensor: cache[0] shape [B, H, capacity, D]
                # values tensor: cache[1] shape [B, H, capacity, D]
                k_shape = tuple(kv.cache[0].shape)
                v_shape = tuple(kv.cache[1].shape)
                tokens_written = kv.end_offset.max().item()
                tokens_attended = min(tokens_written, kv.capacity)
                log.warning(
                    "[KV-DEBUG] frame=%d  layer0.context=%s  "
                    "key_cache_shape=%s  val_cache_shape=%s  "
                    "tokens_written=%d  tokens_attended=%d",
                    step_index, attn.context,
                    k_shape, v_shape,
                    tokens_written, tokens_attended,
                )
                _kv_debug_remaining[0] -= 1
                if _kv_debug_remaining[0] == 0:
                    log.warning("[KV-DEBUG] Debug complete — suppressing further KV prints.")
            except Exception as e:
                log.warning("[KV-DEBUG] Error reading KV state: %s", e)
        # ─────────────────────────────────────────────────────────────────────

        # Reset streaming state on the inference thread so that all subsequent
        # GPU calls share the same CUDA stream as the torch.compile graph capture.
        def _reset():
            mimi.reset_streaming()
            lm_gen.reset_streaming()

        await loop.run_in_executor(executor, _reset)

        buf = np.zeros(0, dtype=np.float32)
        skip_frames = 1
        use_cuda = (device == "cuda")

        async for message in ws:
            if message.type == aiohttp.WSMsgType.BINARY:
                data = message.data
                if not data:
                    continue
                kind = data[0]
                if kind == 0x01:
                    # Incoming PCM audio (float32, 24kHz, mono)
                    payload = data[1:]
                    if len(payload) % 4 != 0:
                        log.warning("Unexpected PCM payload length %d", len(payload))
                        continue
                    pcm = np.frombuffer(payload, dtype=np.float32)
                    buf = np.concatenate([buf, pcm])

                    # Warn if the input queue is building up (we're falling behind)
                    queued_frames = len(buf) // frame_size
                    if queued_frames > 2:
                        log.warning(
                            "Input queue backed up: %d frames pending (%.0f ms behind real-time)",
                            queued_frames, queued_frames * frame_budget_ms,
                        )

                    while len(buf) >= frame_size:
                        chunk_np = buf[:frame_size]
                        buf = buf[frame_size:]

                        chunk = torch.from_numpy(chunk_np).to(device=device)[None, None]

                        if skip_frames > 0:
                            skip_frames -= 1

                            def _skip(c=chunk):
                                with torch.no_grad():
                                    mimi.encode(c)
                                mimi.reset_streaming()

                            await loop.run_in_executor(executor, _skip)
                            continue

                        # Run the full encode → LM step → decode pipeline on the
                        # dedicated inference thread so the asyncio event loop is
                        # not blocked for the 100–200 ms each frame takes.
                        # Each stage is bracketed by cuda.synchronize() so the
                        # timestamps reflect actual GPU completion time.
                        def _infer(c=chunk):
                            sync = (lambda: torch.cuda.synchronize()) if use_cuda else (lambda: None)
                            t_start = time.perf_counter()

                            with torch.no_grad():
                                codes = mimi.encode(c)
                                sync()
                                t_enc = time.perf_counter()

                                lm_accum = 0.0
                                dec_accum = 0.0
                                out = []
                                for i in range(codes.shape[-1]):
                                    ta = time.perf_counter()
                                    tokens = lm_gen.step(codes[:, :, i: i + 1])
                                    sync()
                                    tb = time.perf_counter()
                                    lm_accum += tb - ta

                                    # Print KV cache debug info for first 5 frames
                                    _debug_kv_cache(i)

                                    if tokens is None:
                                        continue

                                    tc = time.perf_counter()
                                    out_pcm = mimi.decode(tokens[:, 1:])
                                    sync()
                                    td = time.perf_counter()
                                    dec_accum += td - tc

                                    out_np = out_pcm[0, 0].cpu().numpy().astype(np.float32)
                                    out.append((out_np, tokens[0, 0, 0].item()))

                            t_end = time.perf_counter()
                            timing = (
                                (t_enc   - t_start) * 1000,  # encode_ms
                                lm_accum             * 1000,  # lm_ms
                                dec_accum            * 1000,  # decode_ms
                                (t_end   - t_start) * 1000,  # total_ms
                            )
                            return out, timing

                        results, timing = await loop.run_in_executor(executor, _infer)
                        perf.record(*timing)

                        for out_np, text_token in results:
                            await ws.send_bytes(b"\x01" + out_np.tobytes())
                            if text_token not in (0, 3):
                                text = text_tokenizer.id_to_piece(text_token)
                                text = text.replace("▁", " ")
                                await ws.send_bytes(b"\x02" + text.encode())

                elif kind == 0xFF:
                    break
            elif message.type in (aiohttp.WSMsgType.CLOSED, aiohttp.WSMsgType.ERROR):
                break

        # Print final summary on disconnect
        if perf.frame_count > 0:
            perf._report()


def make_app(server: MoshiServer, static_dir: Path) -> web.Application:
    app = web.Application()
    app.router.add_get("/ws", server.handle_ws)

    async def index(_):
        return web.FileResponse(static_dir / "index.html")

    app.router.add_get("/", index)
    app.router.add_static("/static", static_dir / "static", name="static")
    return app


async def main_async(args):
    server = MoshiServer(device=args.device, hf_repo=args.hf_repo, context=args.context)

    # Start loading asap, in background
    asyncio.create_task(server.load_model())

    static_dir = Path(__file__).parent
    app = make_app(server, static_dir)

    runner = web.AppRunner(app)
    await runner.setup()
    site = web.TCPSite(runner, args.host, args.port)
    log.info("Serving Moshi Test App at http://%s:%d", args.host, args.port)
    await site.start()

    # Keep running until interrupted
    try:
        while True:
            await asyncio.sleep(3600)
    except asyncio.CancelledError:
        pass
    finally:
        await runner.cleanup()


def main():
    parser = argparse.ArgumentParser(description="Moshi Test App Server")
    parser.add_argument("--host", default="localhost", type=str)
    parser.add_argument("--port", default=8998, type=int)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu", type=str)
    parser.add_argument(
        "--hf-repo", default=HF_REPO, type=str,
        help="HuggingFace repo ID for the model checkpoint. "
             "Default is kyutai/moshika-pytorch-bf16 (recommended on sm_87 / "
             "Jetson AGX Orin).  Pass kyutai/moshika-pytorch-q8 to use INT8, "
             "but note that bitsandbytes INT8 kernels run ~3× slower than "
             "native BF16 on this device due to an sm_87 thread-block bug.",
    )
    parser.add_argument(
        "--q8", action="store_true",
        help="Shorthand to load kyutai/moshika-pytorch-q8 instead of the "
             "default BF16 repo.  Not recommended on Jetson AGX Orin (sm_87).",
    )
    parser.add_argument(
        "--context", default=1024, type=int,
        help="KV-cache context window in tokens (frames).  Each token = 80 ms "
             "of audio, so 1024 = ~82 s of conversational history.  Reducing "
             "from the model default (3000) saves ~11 ms/step by reading less "
             "KV-cache data from DRAM.  Only main-transformer layers are "
             "affected; the depformer context window is left unchanged.",
    )
    args = parser.parse_args()
    if args.q8:
        args.hf_repo = "kyutai/moshika-pytorch-q8"
        log.info("--q8 flag set: using kyutai/moshika-pytorch-q8")

    with torch.no_grad():
        asyncio.run(main_async(args))


if __name__ == "__main__":
    main()
