# ZeroRLM

Original, standalone systems lab for **zero-mismatch asynchronous RL** and **cost-aware Recursive Language Model (RLM) execution**.

Full machine-verified report: [`results/BENCHMARK_REPORT.md`](results/BENCHMARK_REPORT.md) · Mistakes & systems log: [`LEARNINGS.md`](LEARNINGS.md).

## Verified Official Public Benchmark Results (`ZeroRLM v2`, H100 SXM5)

Trained `LiquidAI/LFM3-1.7B` (**full-parameter BF16**, persistent CPU-offloaded `AdamW`, **30 optimizer steps**, group-intact `SAPO (τ+=1.0, τ-=1.05)` + Dr. GRPO constant-length denominator + frozen ref `k3` KL `β=0.01`, `enable_prefix_caching=False`, `enforce_eager=True`) strictly on **`oolongbench/oolong-synth` `validation`** (`spam`, `trec_coarse`) and evaluated on **strictly disjoint cross-domain `test`** (8 unseen datasets) + **all `378` `evalplus/mbppplus`** problems:

| Official Benchmark | Base `LFM3-1.7B` | Post-RL (`30` steps) | Delta | Notes |
| :--- | ---: | ---: | ---: | :--- |
| **`oolongbench/oolong-synth` `test` (`n=144`, official `0.75^|y-ŷ|`)** | `0.5265` | **`0.5591`** | **`+3.26 pts`** | `direct` no-REPL probe = `0.0168` (`1.04%`) |
| `oolongbench/oolong-synth` `test` (`n=144`, exact Pass@1) | `51.39%` (`74/144`) | **`54.17%`** (`78/144`) | **`+2.78 pts`** | trunc **`25.0% → 18.1%`**, len **`-560.6 tok`**, hack **`1.39% → 0.00%`** |
| `oolongbench/oolong-synth` `32,768`-tok context | `70.0%` | **`80.0%`** | **`+10.0 pts`** | `MONTH_YEAR` stayed `0.00%` (follow-up target) |
| **`evalplus/mbppplus` `test` (all `378`, OOD coding guard)** | `69.58%` (`263/378`) | **`70.37%`** (`266/378`) | **`+0.79 pts`** | **Zero catastrophic forgetting** (`syn 11→8`, `NameErr 28→25`) |

- **Training health:** `95.0%–98.3%` active groups (`57/57/59` of `60`), `11,149–11,439 tok/s` eager rollouts, `grad_norm 0.223 → 0.156`, `KL_old 0.0023 → 0.0005`, `KL_ref 0.0023 → 0.0090`, `IS P99 1.217 → 1.112`.
- **Saved checkpoint:** Modal Volume `zerorlm-artifacts:/artifacts/lfm3-1.7b-zerorlm-oolong-v2`.
- **Honest variance note:** on `n=144`, `SE ≈ ±4.1%` (`+4` exact tasks); `DATE` (`+18.2`), `USER` (`+11.5`), and `LABEL` (`+7.4`) rose while `NUMERIC` (`-8.9`) and `COMPARISON` (`-7.4`) dipped.

## Verified Systems & Infra Benchmarks (Dec 2026)

| Benchmark | Hardware / Placement | Headline Result (Raw JSON Verified) | Est. Cost |
| :--- | :--- | :--- | ---: |
| Persistent JSONL REPL Pipe vs `sb.exec` | Modal Function → Sandbox (in-region, `n=20`) | **`32.3 ms` P50 / `33.3 ms` P99** vs `46.2 / 395.9 ms` (`sb.exec`) and `795.0 / 1111.3 ms` (cold) — **`24.62×` P50 / `11.89×` tighter P99** | `~$0.0002` |
| Unconfounded vLLM vs PyTorch BF16 Parity | `L40S`, `vllm==0.35.0`, `LFM3-1.7B` | `cudagraph_vs_eager` (`KL=0.000162`, `max_abs=0.2412`) is **`8.1×` worse KL** than `cache_hit_vs_miss` (`KL=0.000020`) | `$0.0935` |
| Wave-Batched Multi-Turn RLM vs Direct (probe) | `L40S`, `n=64`, `max_tokens=1024` | Direct `0.0%` vs ZeroRLM **`78.12%`**, peak **`6,615.3 tok/s`** (`65.2×` vs `bs=1`) | *(incl. above)* |
| v0.1 Synthetic RLVR Probes *(superseded by v2 above)* | `L40S` easy (`$0.15`) + `H100` hard (`$0.62`) | `95.3%→92.2%` / `30.6%→34.7%` (probe-grade only; bugs fixed in `oolong_rlvr.py`) | `$0.7705` |
| **`ZeroRLM v2` Official Probe (`oolong` + `MBPP+`)** | **`H100 SXM5`**, `vllm==0.35.0` eager | Caught `DATE`/`COMPARISON` scorer bugs + `think=off` EOS break | `$0.4724` |
| **`ZeroRLM v2` Full-Param RLVR (`oolong` + `MBPP+`)** | **`H100 SXM5`**, `30` steps, `1,440` rollouts | **`+3.26 pts` OOLONG, `-6.94 pts` trunc, `+0.79 pts` MBPP+** | **`$1.3997`** |

Total cumulative live session spend (including all failed debug probes & `triton-cache-loader` live repros): **`~$3.23`** out of `$489.94` (**`~$486.71` / `99.3%` intact**).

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
modal run zerorlm/oolong_rlvr.py --mode probe --out results/oolong_v2_probe.json
modal run zerorlm/oolong_rlvr.py --mode train --enable-thinking --out results/oolong_v2_train.json
```

*(Note: `triton-cache-loader==0.1.1` fixed fork-safety and `triton==3.8.0` `CacheManager` subclass checks and is live on PyPI; Bug #3 — `ir.module` passed to `put()` during autotuning — is tracked for `v0.1.2`. `SGLang` merged `Lfm3ForCausalLM` on `main` / `lmsysorg/sglang:dev-lfm3`, not yet on PyPI.)*
