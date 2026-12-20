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

## 6. Additional Verified Live Systems Findings

- **`vllm==0.35.0` hybrid allocator waste on `Lfm3ForCausalLM`:** logs `Padding mamba page size by 433.33%` and `Add 4 padding layers, may waste at most 66.67% KV cache memory` (vs `0.76%` on `Qwen3.5-9B`).
- **`triton-cache-loader==0.1.0` real-world fixes shipped as `v0.1.1` (`1661afc`, `89 passed, 1 skipped`, live on PyPI):**
  1. `ArchSyncedCacheManager` & `ArchArtifactRemoteBackend` now subclass `triton.runtime.cache.CacheManager` / `RemoteCacheBackend` (passes `triton==3.8.0` `knobs.py:171`).
  2. `cuInit(0)` runs in an isolated throwaway subprocess during `import triton` so parent processes stay fork-safe for `vLLM V1 EngineCore` with bit-identical `arch_id` & `sm_count`.
- **Bug #3 discovered live (`v0.1.2` backlog):** on `triton==3.8.0`, `torch._inductor` autotuning passes a `triton._C.libtriton.ir.module` object to `ArchSyncedCacheManager.put()`, raising `TypeError: a bytes-like object is required`.
