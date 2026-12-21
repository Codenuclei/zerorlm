# ZeroRLM — Verified Live Systems Benchmark Report

All numbers below were measured live on Modal GPUs/Sandboxes (zero synthetic estimates).

## 1. Modal Sandbox Multi-Turn RLM Execution Bottleneck

- Turns per mode: `12` | Est. cost: **`$0.00058`**

| Execution Pattern | P50 (ms) | P95 (ms) | P99 (ms) | Inner Exec P50 (ms) | Errors | Speedup vs Cold |
| :--- | ---: | ---: | ---: | ---: | ---: | :---: |
| Cold `Modal.Sandbox.create` | `1134.9` | `1645.5` | `1933.1` | — | `0` | `1.00x` |
| Naive Warm `sb.exec('python3 -c ...')` | `659.2` | `1227.2` | `1662.0` | — | `0` | `1.72x` |
| **ZeroRLM Persistent `stdin`/`stdout` REPL Pipe** | **`195.6`** | **`364.0`** | **`391.3`** | **`0.302`** | `0` | **`5.8x`** |

- Persistent pipe vs naive warm `sb.exec`: **`3.37x` faster P50**.
- Note: `0.302 ms` inner Python execution means **>99.85%** of `195.6 ms` is local-to-Modal network RTT (co-locating inside Modal eliminates it).

### 1b. In-Region Modal Fabric (Function -> Sandbox, Zero Laptop RTT)

| Execution Pattern | P50 (ms) | P95 (ms) | P99 (ms) | Inner Exec P50 (ms) | Errors | Speedup vs Cold |
| :--- | ---: | ---: | ---: | ---: | ---: | :---: |
| Cold `Modal.Sandbox.create` (`n=12`) | `795.0` | `1082.1` | `1111.3` | — | `0` | `1.00x` |
| Naive Warm `sb.exec` (`n=20`) | `46.2` | `264.1` | `395.9` | — | `0` | `17.21x` |
| **ZeroRLM Persistent REPL Pipe (`n=20`)** | **`32.3`** | **`33.2`** | **`33.3`** | **`0.19`** | `0` | **`24.62x`** |

- Tail-latency kill: **`1.0 ms` P50→P99 spread** vs **`395.9 ms` P99** on naive `sb.exec` (**`11.89x` lower P99!**).

## 2. `LiquidAI/LFM3-1.7B` — Unconfounded vLLM vs PyTorch BF16 Parity (`L40S`)

- Architecture: LFM3 tri-hybrid (13 gated short conv + 5 SWA + 6 global GQA), pure text-generation
- Total runtime: `169.0s` | Est. GPU cost: **`$0.0935`**

### 2a. Against PyTorch Eager BF16 Trainer Reference

| vLLM Mode | Tokens | `diff<=1e-6` | `diff<=1e-3` | `diff<=1e-2` | Mean |Abs| | P99 |Abs| | Max |Abs| | Mean KL (`k3`) | IS Ratio Std | IS Ratio P99 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `eager_nocache_decode_all8` | 768 | 0.2708 | 0.8529 | 0.9284 | 0.003272 | 0.079619 | 0.153582 | 0.000109 | 0.014314 | 1.025454 |
| `eager_nocache_prefill_all8` | 768 | 0.2552 | 0.8542 | 0.9297 | 0.003317 | 0.083156 | 0.153582 | 0.000111 | 0.014642 | 1.031251 |
| `eager_prefixcache_hit_7` | 672 | 0.2619 | 0.8467 | 0.9271 | 0.003309 | 0.083827 | 0.153582 | 0.000109 | 0.014379 | 1.025812 |
| `cudagraph_prefixcache_hit_7` | 672 | 0.2842 | 0.8571 | 0.9420 | 0.002555 | 0.052103 | 0.240069 | 0.000106 | 0.015327 | 1.041785 |

### 2b. Isolated Internal vLLM Drift Factors (Unconfounded)

| Isolated Comparison | Tokens | `diff<=1e-6` | `diff<=1e-3` | Mean |Abs| | Max |Abs| | Mean KL (`k3`) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `prefill_vs_decode_same_engine` | 768 | 0.2838 | 0.8867 | 0.001956 | 0.107808 | 0.000049 |
| `cache_hit_vs_miss_same_prefill_eager` | 672 | 0.8080 | 0.9717 | 0.000677 | 0.107808 | 0.000020 |
| `cudagraph_vs_eager_same_cache_hit` | 672 | 0.2857 | 0.8452 | 0.003826 | 0.241232 | 0.000162 |

## 3. Wave-Batched Multi-Turn RLM vs Direct No-REPL (`n=64` Tasks)

| Policy Mode | Exact Pass@1 | Elapsed (s) | Notes |
| :--- | ---: | ---: | :--- |
| Direct (context stuffed in prompt) | **`0.0%`** | `39.29` | truncated prompts: `32` |
| **ZeroRLM (isolated persistent REPL)** | **`78.1%`** | `29.47` | `prefill:decode=1.149:1`, turn truncations: `58` |

- REPL Python exec latency: **P50 `0.146 ms`**, **P99 `0.455 ms`**.

### Wave-Batched Decode Throughput

| Turn | Batch Size | Gen Tokens | Elapsed (s) | Aggregate Decode (`tok/s`) |
| :---: | :---: | ---: | ---: | ---: |
| 1 | 64 | 48959 | 7.4 | **`6615.3`** |
| 2 | 41 | 30981 | 7.7 | **`4025.2`** |
| 3 | 25 | 20563 | 7.34 | **`2802.6`** |
| 4 | 17 | 13095 | 6.98 | **`1877.2`** |

## 4. End-to-End `SAPO + Dr. GRPO` RLVR Training & Offline LoRA Bake (`LFM3-1.7B`)

- Algorithm: `SAPO (tau_pos=1.0, tau_neg=1.05) + Dr. GRPO unbiased centering + offline LoRA bake (r=32, alpha=64)`
- Total runtime: `271.45s` | Est. GPU cost: **`$0.1501`**
- Baked artifact: `zerorlm-artifacts:/lfm3-1.7b-zerorlm-baked`

### Held-Out Disjoint Eval (`n=64`, seed `9000`, `max_tokens=2048`)

| Checkpoint | Pass@1 | `needle_agg` | `kernel_spec` | Truncation Rate | Hack Rate | Mean Gen Toks |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| Base `LFM3-1.7B` | **`95.31%`** | `93.75%` | `96.88%` | `3.12%` | `0.00%` | `679.1` |
| Post-RL Baked (`r=32`) | `92.19%` | `90.62%` | `93.75%` | `3.12%` | `0.00%` | `748.0` |

*(Note: at `95.31%` base accuracy on `n=64`, tasks are near ceiling saturation; `-3.12 pts` = 2 tasks. Remaining `needle_agg` failures were `exp=0, ans=''` empty-output edge cases.)*

### Training Rounds Telemetry

| Round | Mean Reward | Eff. Batch | All-Zero Grps | Trunc Rate | Hack Rate | Mean KL (`k3`) | IS P99 | Grad Norm |
| :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | `0.7936` | `1.00` | `0.00` | `6.25%` | `2.08%` | `0.000262` | `1.0845` | `0.0217` |
| 2 | `0.8142` | `1.00` | `0.00` | `4.86%` | `1.39%` | `0.000266` | `1.0888` | `0.0265` |
## 5. Hard Non-Saturated RLVR Run (`H100 SXM5` + FA3, `n=72` Disjoint Tasks)

- Algorithm: `SAPO (tau_pos=1.0, tau_neg=1.05) + Dr. GRPO + length-sorted micro-batch (mb=2) + chunked 256-tok lm_head + offline LoRA bake (r=32, alpha=64)`
- Config: `20` train/family × `G=8` (`480` concurrent wave-batched rollouts/round × `3` rounds = **`1,440` trajectories**), `lr=3e-05`, `max_tokens=2048`
- Eval: `72` strictly disjoint unseen tasks (`24`/family, seed `9000+`) | Total runtime: `520.47s` | Est. GPU cost: **`$0.6204`**
- Baked artifact: `zerorlm-artifacts:/lfm3-1.7b-zerorlm-hard-baked`
- Runtime note: `triton-cache-loader==0.1.1` passed `CacheManager` subclass check (`cm_subclass=true`), but `TRITON_CACHE_LOADER_DISABLE=1` was set for this run to bypass Bug #3 in `triton==3.8.0` (`put()` receives `ir.module`). Raw JSON metadata hardcoded `mb=4` and `fork_safe_default_no_workarounds=true`; `config.micro_batch_size=2` is authoritative.

### Held-Out Disjoint Eval (`n=72`, `max_tokens=2048`)

| Checkpoint | Pass@1 (Correct) | `kv_lru_sim` | `moe_cap_sim` | `async_rl_filter` | Truncation Rate | `ast_gate` Rate* | Mean Gen Toks | Decode (`tok/s`) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Base `LFM3-1.7B` | `30.56%` (22/72) | `25.00%` | `4.17%` | `62.50%` | `76.39%` | `5.56%` | `1834.0` | `1669.6` (79.09s) |
| **Post-RL Baked (`r=32`)** | **`34.72%`** (25/72) | **`54.17%`** | `4.17%` | `45.83%` | **`66.67%`** | `6.94%` | **`1659.7`** | **`3513.9`** (34.01s) |
| **Delta** | **`+4.16 pts`** | **`+29.17 pts`** | `+0.00 pts` | `-16.67 pts` | **`-9.72 pts`** | `+1.38 pts` | **`-174.3`** | warm cache |

*(`ast_gate` / `hack_rate` in this script counts `ast_gate:syntax` parse errors from truncated outputs alongside blocked imports/calls; it over-reports syntax truncations as hacks.)*

**Honest Variance Note:** `+4.16 pts` net (`+3` tasks on `n=72`) mixes a strong **`+29.17 pts` gain on `kv_lru_sim` (`6/24 → 13/24`)** with a **`-16.67 pts` regression on `async_rl_filter` (`15/24 → 11/24`)** and flat `moe_cap_sim` (`1/24 → 1/24`). Truncation dropped **`-9.72 pts`** and mean output shortened by **`174.3` tokens**. Higher sample count + per-family curriculum + syntax/hack metric separation are clear follow-ups.

### Training Rounds Telemetry (`480` concurrent wave-batched rollouts/round, `128` updated/round)

| Round | Pass@1 | Mean Reward | Eff. Batch | All-Zero Grps | Trunc Rate | `ast_gate`* | Rollout (`tok/s`) | Mean KL (`k3`) | IS P99 | Grad Norm | Round (s) |
| :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | `31.04%` | `0.2492` | `0.6667` | `0.3333` | `89.38%` | `4.79%` | **`10782.3`** | `0.000393` | `1.1017` | `0.0170` | `126.09` |
| 2 | `29.38%` | `0.2419` | `0.6500` | `0.3500` | `83.75%` | `6.46%` | **`7858.9`** | `0.000372` | `1.1004` | `0.0181` | `148.84` |
| 3 | `32.29%` | `0.2679` | `0.7000` | `0.3000` | `80.00%` | `4.79%` | **`11943.1`** | `0.000369` | `1.1006` | `0.0158` | `108.84` |

## 6. Official Public Benchmark & Full-Param RLVR (`oolong-synth` + `MBPP+`)

Fixes all 5 defects found in the v0.1 synthetic probes: real cross-domain public datasets (`oolongbench/oolong-synth` `validation` → `test`, 8 unseen datasets), official `abertsch72/oolong` scorer (`0.75^|y-ŷ|` / exact), OOD coding guard (`evalplus/mbppplus` all `378` problems), group-intact mini-batching (`Σ adv = 0` strictly preserved), full-parameter BF16 + persistent CPU-offloaded `AdamW` (`30` steps), official Qwen `SAPO (τ+=1.0, τ-=1.05)` + Dr. GRPO constant-length norm + frozen ref `k3` KL (`β=0.01`), `enable_prefix_caching=False`, `enforce_eager=True`, and strict `syntax_error` vs `policy_hack` separation.

### 6a. Base Model Probe (`H100`, `$0.4724`, `396.34s`)

| Eval Mode (`LFM3-1.7B`) | `n` | Official Score | Exact Pass@1 | Truncation | Mean Toks |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `oolong-synth` `direct` no-REPL (`think=off`, `512`) | 96 | `0.0168` | `1.04%` (1/96) | `97.92%` | `507.1` |
| `oolong-synth` `RLM` (`think=off`, `1536`) | 96 | `0.0312` | `3.12%` (3/96) | `98.96%` | `1534.1` |
| `oolong-synth` `RLM` (`think=on`, `4096`, pre-fix scorer) | 96 | `0.2429` | `23.96%` (23/96) | `68.75%` | `3729.1` |
| `evalplus/mbppplus` (`think=off`, `1024`) | 378 | — | **`68.52%`** (259/378) | `15.61%` | `332.5` |

### 6b. Full-Param Persistent RLVR (`H100`, `30` steps, `$1.3997`, `1174.21s`)

| Official Benchmark | Base | Post-RL | Delta | Trunc Base → Post | Mean Toks Base → Post |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `oolong-synth` `test` (`n=144`, **official score**) | `0.5265` | **`0.5591`** | **`+3.26 pts`** | `25.00% → 18.06%` | `3760.2 → 3199.6` |
| `oolong-synth` `test` (`n=144`, exact Pass@1) | `51.39%` (74/144) | **`54.17%`** (78/144) | **`+2.78 pts`** | syntax `4.86% → 3.47%` | hack `1.39% → 0.00%` |
| `evalplus/mbppplus` `test` (**all `378`**, OOD guard) | `69.58%` (263/378) | **`70.37%`** (266/378) | **`+0.79 pts`** | `14.29% → 14.29%` | `326.9 → 326.7` |

#### `oolong-synth` Per-Answer-Type & Context-Length Breakdown

| Bucket | Base | Post-RL | Delta (pts) |
| :--- | ---: | ---: | ---: |
| `ANSWER_TYPE.COMPARISON` | `66.67%` | `59.26%` | `-7.41` |
| `ANSWER_TYPE.DATE` | `27.27%` | `45.45%` | `+18.18` |
| `ANSWER_TYPE.LABEL` | `55.56%` | `62.96%` | `+7.40` |
| `ANSWER_TYPE.MONTH_YEAR` | `0.00%` | `0.00%` | `+0.00` |
| `ANSWER_TYPE.NUMERIC` | `76.22%` | `67.36%` | `-8.86` |
| `ANSWER_TYPE.USER` | `65.38%` | `76.92%` | `+11.54` |
| `ctx_len=1024` | `46.67%` | `50.44%` | `+3.77` |
| `ctx_len=2048` | `48.08%` | `63.46%` | `+15.38` |
| `ctx_len=4096` | `48.00%` | `34.25%` | `-13.75` |
| `ctx_len=8192` | `63.41%` | `58.65%` | `-4.76` |
| `ctx_len=16384` | `45.45%` | `54.55%` | `+9.10` |
| `ctx_len=32768` | `70.00%` | `80.00%` | `+10.00` |

**Honest Variance Note:** On `n=144`, `SE ≈ ±4.1%` (`+4` exact tasks). All aggregate quality metrics moved positively (`+3.26 pts` official, `-6.94 pts` truncation, `-560.6` mean tokens, `-1.39 pts` syntax error, `policy_hack 1.39% → 0.00%`, `MBPP+ +0.79 pts` zero forgetting), while `ANSWER_TYPE.MONTH_YEAR` remained `0.00%` and `NUMERIC`/`COMPARISON` dipped (`-8.86` / `-7.41 pts`). Scaling to `n=500+` eval and more steps targeting `MONTH_YEAR` is the clear next step.

#### Training Rounds Telemetry (`480` concurrent rollouts/round, `10` steps/round)

| Round | Pass@1 | Mean Reward | Eff. Batch | Trunc | Syntax | Hack | Rollout (`tok/s`) | `grad_norm` | `KL_old` | `KL_ref` | IS P99 |
| :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | `50.83%` | `0.4008` | `0.9500` | `40.21%` | `7.71%` | `1.87%` | **`11428.4`** | `0.2231` | `0.002305` | `0.002349` | `1.2169` |
| 2 | `59.38%` | `0.5521` | `0.9500` | `22.92%` | `4.79%` | `1.67%` | **`11149.0`** | `0.2024` | `0.000576` | `0.008456` | `1.1127` |
| 3 | `56.25%` | `0.5126` | `0.9833` | `28.33%` | `3.96%` | `1.87%` | **`11438.7`** | `0.1561` | `0.000495` | `0.008989` | `1.1116` |

### 6c. Difficulty-Weighted Full-Param RLVR v3 (`H100`, `$3.75`, `3,145.95s`)

Trained from the v2 checkpoint on eligible `oolong-synth` validation rows (`spam` + `trec_coarse`, context ≤65,536 tokens), with 2× sampling for `MONTH_YEAR`, `DATE`, and `COMPARISON`. The held-out test split was used only for evaluation. Six rounds of `72 prompts × G=8` produced `3,456` on-policy rollouts and `70` persistent CPU-offloaded AdamW optimizer steps (`lr=2.5e-6`, frozen base KL reference `β=0.015`).

#### Apples-to-Apples Cross-Domain Eval (`oolong-synth` test, `n=300`)

| Metric | Base Turn-1 | v3 Turn-1 | Delta | Base Turn-2 | v3 Turn-2 | Delta |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| Official score | `0.5325` | **`0.6418`** | **`+10.93 pts`** | `0.6558` | **`0.7295`** | **`+7.37 pts`** |
| Exact Pass@1 | `52.00%` (156/300) | **`62.00%`** (186/300) | **`+10.00 pts`** | `64.33%` (193/300) | **`70.67%`** (212/300) | **`+6.34 pts`** |
| Turn-2 retries / fixed-to-exact | — | — | — | `87 / 37` | `65 / 26` | — |

Turn-2 retries only execution/format failures and uses an isolated REPL with traceback feedback; it does not retry incorrect executable answers. Approximate exact-rate standard error at `n=300` is `±2.8` percentage points.

#### Fixed v2 Subset and OOD Coding Guard

| Exact v2 `oolong-synth` test subset (`n=144`) | v3 Turn-1 | v3 Turn-2 |
| :--- | ---: | ---: |
| Official score / exact Pass@1 | `0.5760` / `56.25%` (81/144) | `0.6663` / `65.28%` (94/144) |

| OOD coding guard | Base | v3 | Delta |
| :--- | ---: | ---: | ---: |
| `evalplus/mbppplus` test (all `378`) | `70.11%` (265/378) | **`70.11%`** (265/378) | `0.00 pts` |

The v2-subset v3 scores use the corrected `MONTH_YEAR` scorer. The n=300 base-versus-v3 comparison above uses that same scorer for both checkpoints.

Checkpoint: `zerorlm-artifacts:/artifacts/lfm3-1.7b-zerorlm-oolong-v3`.

## 7. Additional Verified Live Systems Findings

- **`vllm==0.35.0` hybrid allocator waste on `Lfm3ForCausalLM`:** logs `Padding mamba page size by 433.33%` and `Add 4 padding layers, may waste at most 66.67% KV cache memory` (vs `0.76%` on `Qwen3.5-9B`).
- **`triton-cache-loader==0.1.0` real-world fixes shipped as `v0.1.1` (`1661afc`, `89 passed, 1 skipped`, live on PyPI):**
  1. `ArchSyncedCacheManager` & `ArchArtifactRemoteBackend` now subclass `triton.runtime.cache.CacheManager` / `RemoteCacheBackend` (passes `triton==3.8.0` `knobs.py:171`).
  2. `cuInit(0)` runs in an isolated throwaway subprocess during `import triton` so parent processes stay fork-safe for `vLLM V1 EngineCore` with bit-identical `arch_id` & `sm_count`.
- **Bug #3 discovered live (`v0.1.2` backlog):** on `triton==3.8.0`, `torch._inductor` autotuning passes a `triton._C.libtriton.ir.module` object to `ArchSyncedCacheManager.put()`, raising `TypeError: a bytes-like object is required`.
