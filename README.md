# ZeroRLM

Original, standalone systems lab for **zero-mismatch asynchronous RL** and **cost-aware Recursive Language Model (RLM) execution**.

Full machine-verified report: [`results/BENCHMARK_REPORT.md`](results/BENCHMARK_REPORT.md) · Mistakes & systems log: [`LEARNINGS.md`](LEARNINGS.md).

## Verified Live Modal Highlights (Dec 2026)

| Benchmark | Hardware / Placement | Headline Result (Raw JSON Verified) | Est. Cost |
| :--- | :--- | :--- | ---: |
| Persistent JSONL REPL Pipe vs `sb.exec` | Modal Function → Sandbox (in-region, `n=20`) | **`32.3 ms` P50 / `33.3 ms` P99** vs `46.2 / 395.9 ms` (`sb.exec`) and `795.0 / 1111.3 ms` (cold) — **`24.62×` P50 / `11.89×` tighter P99** | `~$0.0002` |
| Unconfounded vLLM vs PyTorch BF16 Parity | `L40S`, `vllm==0.35.0`, `LFM3-1.7B` | `cudagraph_vs_eager` (`KL=0.000162`, `max_abs=0.2412`) is **`8.1×` worse KL** than `cache_hit_vs_miss` (`KL=0.000020`) | `$0.0935` |
| Wave-Batched Multi-Turn RLM vs Direct | `L40S`, `n=64`, `max_tokens=1024` | Direct `0.0%` (32 truncated > 15K tok) vs ZeroRLM **`78.12%`**, peak **`6,615.3 tok/s`** (`65.2×` vs `bs=1`) | *(incl. above)* |
| Saturated Easy Suite RLVR (`needle_agg` + `kernel_spec`) | `L40S`, `n=64`, `max_tokens=2048` | `95.31% → 92.19%` (`-3.12 pts`; ceiling saturation, logged honestly) | `$0.1501` |
| **Hard Non-Saturated RLVR (`kv_lru`, `moe_cap`, `async_rl`)** | **`H100 SXM5` + FA3**, `n=72` disjoint, `1,440` rollouts | **`30.56% → 34.72%` (`+4.16 pts`)**, trunc **`-9.72 pts`**, mean len **`-174.3 tok`**, peak **`11,943.1 tok/s`** (`kv_lru_sim`: `25.0% → 54.2%`, `async_rl_filter`: `62.5% → 45.8%`) | **`$0.6204`** |

Total live session spend (including failed debug probes & `triton-cache-loader` live repros): **`~$1.36`** out of the `$489.94` credit pool (`>99.7%` preserved for Project #2).

## Architecture

1. **Inference / Trainer ↔ Sampler Parity (`zerorlm/mismatch.py`)**: Exact per-token logprob drift, `diff 0` checks, Schulman `k3` KL, IS ratio diagnostics by staleness bin, and late-2026 estimators: **SAPO**, **CISPO**, **GSPO**, **Dr. GRPO**, **REINFORCE Zero**, **DDIS**, plus legacy clipped GRPO.
2. **Hardened RLM REPL Sandbox (`zerorlm/sandbox.py`)**: Isolated subprocess Python REPL with `ctx` offloading, bounded `llm_batch` budgets, stdout cap, AST safety gate, deterministic SHA-256 JSONL replay, and anti-reward-hacking `answer` contract.
3. **Async Warm-Pool Scheduler (`zerorlm/pool.py`)**: Pre-warmed worker pool, per-token policy version tagging, `max_staleness` masking, versioned KV-cache salt keys, and P50/P95/P99 + truncation-rate telemetry.
4. **Procedural Systems Tasks (`zerorlm/tasks.py`, `zerorlm/hard_tasks.py`)**: Zero-leakage generators with locally verified deterministic oracles (`kv_lru_sim`, `moe_cap_sim`, `async_rl_filter`).
5. **Live Modal Runners & Report Builder (`zerorlm/modal_bench.py`, `inregion_pipe_bench.py`, `lfm3_*.py`, `report.py`)**: Per-second cost-capped GPU/Sandbox experiments and reproducible Markdown report generation directly from raw JSON artifacts.

## Saved Artifacts (Modal Volume `zerorlm-artifacts`)

- `/lfm3-1.7b-zerorlm-baked` — offline-merged (`merge_and_unload()`) checkpoint from easy-suite run (`task-292`).
- `/lfm3-1.7b-zerorlm-hard-baked` — offline-merged checkpoint from H100 FA3 hard 72-task RLVR run (`task-420`).

## Local Verification & Report Regeneration (`$0.00`)

```bash
python3 -m unittest discover -s tests -v
python3 -m zerorlm.cli demo --tasks 6 --out results/local_demo.json
python3 -m zerorlm.report
```

## Live Reproduction Commands (Modal)

```bash
modal run zerorlm/inregion_pipe_bench.py
modal run zerorlm/lfm3_rlm_bench.py
modal run zerorlm/lfm3_hard_rlm_train.py
```

*(Note: `triton-cache-loader==0.1.1` fixed fork-safety and `triton==3.8.0` `CacheManager` subclass checks and is live on PyPI; Bug #3 — `ir.module` passed to `put()` during autotuning — is tracked for `v0.1.2`.)*
