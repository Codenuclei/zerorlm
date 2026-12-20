# ZeroRLM — Engineering Learnings & Mistakes Log

Every real failure, root cause, verified fix, and systems finding from building and benchmarking `ZeroRLM` on live Modal GPUs/Sandboxes (Dec 2026).

---

## 1. Mistakes Caught & Fixed (Never Repeat)

| # | Failure / Miss | Exact Root Cause | Cost | Verified Fix |
| :---: | :--- | :--- | ---: | :--- |
| 1 | `Qwen/Qwen3.5-9B` crashed in `vllm-0.19.1` (`Found 1 <|image_pad|> tokens but no images were passed`) | `Qwen3.5-9B` uses VL wrapper `Qwen3_5ForConditionalGeneration`; local repo already had `limit_mm_per_prompt={"image": 0, "video": 0}` in `neurips26-repro-2606-26080/modal_repro.py:171` and `"language_model_only": True` in `modal_train.py:161` | `$0.116` | Always `tgrep` existing local Modal scripts first; pass `limit_mm_per_prompt={"image": 0, "video": 0}` or use pure `text-generation` models (`Lfm3ForCausalLM`, `NemotronHForCausalLM`). |
| 2 | Unpinned `pip_install("transformers", "vllm")` silently downgraded `vllm` `0.35.0 → 0.19.1` | `transformers-5.27.1` conflicted with `vllm==0.35.0` (`<5.26.0`), losing native `Lfm3ForCausalLM` (added in `vllm==0.34.0`) and crashing in `TransformersForCausalLM` (`8192 vs 16`) | `$0.033` | Pin `vllm==0.35.0` and let vLLM resolve compatible `torch`/`transformers`; assert `vllm >= 0.34` at startup. |
| 3 | `direct_prompts` exceeded `max_model_len=8192` (`8193` input tokens) | Character-based truncation (`20,000` chars) ignored token density of Python dicts | `$0.025` | Truncate on tokenized `prompt_token_ids`, never raw chars; use `max_model_len=16384`. |
| 4 | Sequential `batch=1` RLM rollout loop crawled at `101.4 tok/s` on L40S (`~10s/turn`) | Called `llm.generate([rendered])` inside a per-task loop on a `3.46 GB` model leaving `93%` of VRAM idle | `$0.022` | Wave-batch all active trajectories together per turn (`64` concurrent → **`6,615.3 tok/s`**, **`65.2×`** speedup!). |
| 5 | `max_tokens=1024` starved `LFM3-1.7B` mid-turn (`58` turn truncations → `78.1%` Pass@1) | Repeating the exact `bitslice.art` token-starvation bug on verbose coding turns | — | Bump turn budget to `max_tokens=2048` → **`95.31%` Pass@1** (`3.12%` truncation rate on the same family!). |
| 6 | Confounded initial parity test (`eager_nocache` decode vs `prompt_logprobs` prefill) | Mixed prefill-vs-decode rounding with prefix-cache hit-vs-miss drift | — | Added separate `eager_nocache_prefill` control + pre-warmed prompt `#0` separately before scoring `#1..#7`. |
| 7 | `LoraConfig(alpha=64)` caught in pre-flight code review | PEFT expects `lora_alpha=64`, not `alpha=64` | `$0.00` | Always review kwargs pre-flight before paying GPU cold-start. |
| 8 | `triton-cache-loader==0.1.0` broke `vLLM V1 EngineCore` (`fork()` after `cuInit(0)`) | In-process ctypes CUDA probe ran inside parent process during `import triton` | `$0.025` | Fixed & shipped in **`triton-cache-loader==0.1.1`** (`1661afc`): run `cuInit(0)` inside a throwaway subprocess during `IN_IMPORT_HOOK=1` (bit-identical `arch_id` + `sm_count`, 100% fork-safe parent). |
| 9 | `triton-cache-loader==0.1.0` failed `triton==3.8.0` `knobs.py:171` (`not of type 'CacheManager'`) | `ArchSyncedCacheManager` did not subclass `triton.runtime.cache.CacheManager` | `$0.042` | Fixed & shipped in **`triton-cache-loader==0.1.1`**: dynamically inherit from `CacheManager` / `RemoteCacheBackend` when Triton is installed (zero runtime deps). |
| 10 | First RL training run (`needle_agg` + `kernel_spec`) saturated at `95.31% → 92.19%` (`-3.12 pts`) | Prompts handed exact Python formulas directly to a `73.5%`-LCB coder + `exp=0, ans=""` empty-output edge case | `$0.150` | Replaced with non-saturated stateful systems simulations (`kv_lru_sim`, `moe_cap_sim`, `async_rl_filter`) with zero empty-zero cases and length-sorted micro-batching (`mb=4`). |
| 11 | Legacy `GRPO` used initially instead of late-2026 frontier RL estimators | Defaulted to older clipping baseline despite `SAPO` already used in `bitslice.art` | `$0.00` | Upgraded `mismatch.py` with `SAPO` (`tau_pos=1.0, tau_neg=1.05`), `CISPO`, `GSPO`, `Dr. GRPO`, `REINFORCE Zero`, and `DDIS`. |
| 12 | `v0.1.1` Windows CI tag failed on `os_link < seq_copy2` | Shared Windows runner Defender/NTFS timing flake (`702ms` vs `182ms`); Linux + other 5 jobs passed | `$0.00` | Reran failed job → all 8/8 CI jobs green & **`triton-cache-loader==0.1.1` live on PyPI**. |
| 13 | `triton-cache-loader==0.1.1` failed in `triton==3.8.0` `ArchSyncedCacheManager.put()` | `torch._inductor` autotuning passed a `triton._C.libtriton.ir.module` object instead of `bytes`/`str` (`TypeError: a bytes-like object is required, not 'triton._C.libtriton.ir.module'`) | `$0.040` | Needs `v0.1.2` fix delegating non-bytes/str objects via Triton 3.8's `FileCacheManager.put()` / IR writer. Disabled hook via `TRITON_CACHE_LOADER_DISABLE=1` for `task-407` and `task-420`. |
| 14 | `task-407` (`L40S`, 44.4 GiB) hit `torch.OutOfMemoryError` (`43.09 / 44.44 GiB`) after logging `33.33%` base | `mb=4` FP32 `[B, T, 128K]` logits backward without gradient checkpointing or chunked `lm_head` | `~$0.11` | Moved to **`H100 SXM5` (80 GB, native FA3, `231 TF/$`)** + `gradient_checkpointing` + `mb=2` + chunked 256-tok `lm_head` → `task-420` finished cleanly in `520.47s` (`$0.6204`). |
| 15 | Minor telemetry/metric bugs spotted in `lfm3_hard_rlm_train.py` post-run audit | (a) Returned JSON hardcoded `mb=4` and `fork_safe_default_no_workarounds=True` even though `config.micro_batch_size=2` and `TRITON_CACHE_LOADER_DISABLE=1` was set; (b) `_score()` flagged `ast_gate:syntax` truncation errors under `hack_rate` | `$0.00` | Fixed return metadata formatting in `lfm3_hard_rlm_train.py`; documented both honestly in `BENCHMARK_REPORT.md` (raw JSON preserved untouched). Split `syntax_err_rate` vs `policy_hack_rate` in Project #2. |

---

## 2. Verified Real Systems Findings (Worth Sharing Publicly)

- **Modal Sandbox RPC overhead kills naive warm reuse:** Cold create = `795.0 ms` P50 (`1,111.3 ms` P99); naive warm `sb.exec` = `46.2 ms` P50 (**`395.9 ms` P99!**); **ZeroRLM persistent `stdin`/`stdout` JSONL REPL daemon** = **`32.3 ms` P50 / `33.2 ms` P95 / `33.3 ms` P99** (`1.0 ms` total spread, **`24.6×` faster P50 / `11.9×` tighter P99** vs `sb.exec`, inner exec `0.190 ms`).
- **Biggest `vLLM==0.35.0` internal numerical drift on `Lfm3ForCausalLM` BF16:** `cudagraph_vs_eager_same_cache_hit` (`max_abs_diff = 0.2412`, `mean_kl_k3 = 0.000162`) is **`8.1×` higher KL** than `cache_hit_vs_miss_same_prefill_eager` (`0.000020`) and **`3.3×` higher** than `prefill_vs_decode` (`0.000049`).
- **Hybrid KV-allocator waste on `Lfm3ForCausalLM` (`vllm==0.35.0`):** `Padding mamba page size by 433.33%` + `Add 4 padding layers, may waste at most 66.67% KV cache memory` (compared to `0.76%` padding on `Qwen3.5-9B`).
- **Information density per byte wins Project #1:** `LFM3-1.7B` (`3.46 GB` BF16 / `~1.0 GB` Q4) beats `Qwen3.5-9B` and `Nemotron-3-Nano-30B-A3B` on `LiveCodeBench v6` (`73.46%`) and `BFCL v4` (`71.39%`), achieving **`21.23 LCB pts/GB` BF16** (`~73.5/GB` at 4-bit).
- **Engine choice for Project #2:** `SGLang` (`RadixAttention`) dominates branching prefix-heavy RLM rollouts (20–40% higher throughput, ~35%+ lower TTFT at >60% prefix overlap); `vLLM` wins day-0 PyPI breadth and `prime-rl`/`veRL` ecosystem.
- **Right-sized GPU selection (Modal Dec 2026):** `L40S` (`$1.99/hr`, HF `$1.80/hr`) wins small startup-bound probes; **`H200 SXM`** (`962 GB/s/$`, `141 GB`) wins 30B–35B MoE decode/live API; **`H100 SXM5`** (`231 TF/$`) wins compute-bound BF16 prefill/training.
- **Hard 72-task RLVR run (`task-420`, `H100 SXM5` + FA3, `520.47s`, `$0.6204`):** `SAPO + Dr. GRPO` over `1,440` wave-batched rollouts (peak **`11,943.1 tok/s`** at `480` trajectories) lifted held-out Pass@1 **`30.56% → 34.72%` (`+4.16 pts`, `22 → 25/72`)**, cut truncation **`76.39% → 66.67%` (`-9.72 pts`)**, and shortened outputs **`-174.3` tokens**. Honest per-family split: `kv_lru_sim` surged **`25.00% → 54.17%` (`+29.17 pts`)**, `moe_cap_sim` stayed flat at `4.17%`, and `async_rl_filter` regressed **`62.50% → 45.83%` (`-16.67 pts`)**. Chunked 256-tok `lm_head` + `gradient_checkpointing` kept backward well inside H100 memory with `mean_kl_k3 ≈ 0.00037–0.00039` and `IS P99 ≈ 1.100–1.102`.

---

## 3. Code Hygiene Rule Going Forward
1. Always `tgrep` local Modal scripts and check `modal.Volume` caches before writing a new runner.
2. Always pin `vllm` (never unpinned `transformers` beside it) and assert the resolved version at startup.
3. Always inspect raw JSONL completions before trusting aggregate accuracy or reward scores.
4. Always run oracle checks locally before spending a single cent on GPUs.
5. Never serve runtime `--lora` in production — always bake offline (`merge_and_unload()`).
