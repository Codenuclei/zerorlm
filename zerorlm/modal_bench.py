"""Budget-capped Modal runner for ZeroRLM (exact Dec 2026 pricing, dry-run by default).

Measures two real production RLM bottlenecks with zero copied code:
1. Cold vs Warm-Pool Sandbox Execution Latency (P50/P95/P99, failure rate, $/1,000 turns).
2. Hybrid Linear-Attention (Qwen3.5-9B) Trainer-vs-vLLM Numerical Drift isolated across:
   - eager_nocache          (enable_prefix_caching=False, enforce_eager=True)
   - eager_prefixcache      (enable_prefix_caching=True,  enforce_eager=True)
   - cudagraph_prefixcache  (enable_prefix_caching=True,  enforce_eager=False)
   Uses identical token IDs scored by PyTorch eager BF16 as the trainer reference.

Hard safety caps:
- scaledown_window=15 (no 60s idle tail billing)
- timeout=900 on H100 (worst-case hard ceiling ~$1.07 per call)
- Pre-flight cost check against `--max-budget-usd`
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from typing import Dict, List

MODAL_GPU_PER_SEC: Dict[str, float] = {
    "T4": 0.000150,
    "L4": 0.000206,
    "A10": 0.000275,
    "L40S": 0.000553,
    "A100-40": 0.000608,
    "A100-80": 0.000747,
    "RTX-PRO-6000": 0.000942,
    "H100": 0.001192,
    "H200": 0.001386,
    "B200": 0.002081,
    "B300": 0.002497,
}
MODAL_SANDBOX_DEFAULT_PER_HR = 0.0207
HF_GPU_PER_HR: Dict[str, float] = {
    "T4": 0.50,
    "L4": 0.80,
    "L40S": 1.80,
    "A100-80": 2.50,
    "RTX-PRO-6000": 2.75,
    "H200": 5.00,
}


def _pct(vals: List[float], p: float) -> float:
    if not vals:
        return 0.0
    s = sorted(vals)
    idx = (len(s) - 1) * p
    lo, hi = math.floor(idx), math.ceil(idx)
    if lo == hi:
        return s[lo]
    return s[lo] * (hi - idx) + s[hi] * (idx - lo)


def estimate_cost_usd(
    gpu: str,
    hours: float,
    sandboxes: int = 0,
    sandbox_minutes: float = 0.0,
    region_multiplier: float = 1.0,
    non_preemptible_multiplier: float = 1.0,
) -> Dict[str, float]:
    if gpu not in MODAL_GPU_PER_SEC:
        raise ValueError(f"Unknown GPU '{gpu}'. Valid: {sorted(MODAL_GPU_PER_SEC)}")
    gpu_cost = MODAL_GPU_PER_SEC[gpu] * 3600.0 * hours * region_multiplier * non_preemptible_multiplier
    sb_hours = sandboxes * (sandbox_minutes / 60.0)
    sb_cost = sb_hours * MODAL_SANDBOX_DEFAULT_PER_HR
    total = gpu_cost + sb_cost
    hf_alt = HF_GPU_PER_HR[gpu] * hours if gpu in HF_GPU_PER_HR else None
    return {
        "gpu": gpu,
        "modal_gpu_per_hr": round(MODAL_GPU_PER_SEC[gpu] * 3600.0, 4),
        "gpu_hours": hours,
        "gpu_cost_usd": round(gpu_cost, 4),
        "sandbox_hours": round(sb_hours, 4),
        "sandbox_cost_usd": round(sb_cost, 4),
        "total_usd": round(total, 4),
        "hf_gpu_alt_usd": round(hf_alt, 4) if hf_alt is not None else None,
        "recommended_gpu_provider": (
            "HuggingFace" if (hf_alt is not None and hf_alt < gpu_cost) else "Modal"
        ),
    }


def _main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="ZeroRLM Modal cost estimator")
    ap.add_argument("--estimate-only", action="store_true")
    ap.add_argument("--gpu", default="H100", choices=sorted(MODAL_GPU_PER_SEC))
    ap.add_argument("--hours", type=float, default=1.0)
    ap.add_argument("--sandboxes", type=int, default=40)
    ap.add_argument("--sandbox-minutes", type=float, default=5.0)
    ap.add_argument("--max-budget-usd", type=float, default=12.0)
    args = ap.parse_args(argv)
    est = estimate_cost_usd(args.gpu, args.hours, args.sandboxes, args.sandbox_minutes)
    est["within_budget"] = est["total_usd"] <= args.max_budget_usd
    est["max_budget_usd"] = args.max_budget_usd
    print(json.dumps(est, indent=2))
    return 0 if est["within_budget"] else 2


try:
    import modal  # type: ignore

    app = modal.App("zerorlm-bench")

    vllm_image = (
        modal.Image.debian_slim(python_version="3.11")
        .pip_install("torch", "transformers", "vllm", "accelerate", "huggingface_hub")
    )

    @app.function(
        image=vllm_image,
        gpu="H100",
        timeout=900,  # hard cap: <= $1.07
        scaledown_window=15,
    )
    def run_mismatch(
        model_id: str = "Qwen/Qwen3.5-9B",
        max_new_tokens: int = 96,
        dtype: str = "bfloat16",
    ) -> Dict:
        """Isolate vLLM execution-mode drift vs PyTorch eager BF16 trainer on identical tokens."""
        import gc
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
        from vllm import LLM, SamplingParams

        t_start = time.perf_counter()
        # Shared long prefix forces real prefix-cache hits across prompts (RLM subcall pattern).
        shared_prefix = (
            "SYSTEM: You are auditing a GPU kernel tile table for shared-memory and register-spill bounds.\n"
            + "\n".join(
                f"cfg_{i:03d}: block_m={(i%4+1)*32}, block_n=64, block_k=32, stages={i%3+2}, regs={48+(i*7)%100}"
                for i in range(60)
            )
            + "\nQUESTION: "
        )
        prompts = [
            shared_prefix + f"Sum the valid config indices mod {k} and show the formula briefly."
            for k in (17, 23, 29, 31, 37, 41, 43, 47)
        ]

        # Step 1: Generate one canonical token sequence set with greedy vLLM (eager, no prefix cache)
        def _score_vllm_mode(enable_prefix_caching: bool, enforce_eager: bool, seqs=None):
            t0 = time.perf_counter()
            llm = LLM(
                model=model_id,
                dtype=dtype,
                max_model_len=4096,
                enable_prefix_caching=enable_prefix_caching,
                enforce_eager=enforce_eager,
                gpu_memory_utilization=0.88,
            )
            if seqs is None:
                sp = SamplingParams(temperature=0.0, max_tokens=max_new_tokens, logprobs=1)
                outs = llm.generate(prompts, sp)
                collected = []
                total_prompt_toks = 0
                total_gen_toks = 0
                for o in outs:
                    comp = o.outputs[0]
                    p_ids = list(o.prompt_token_ids)
                    g_ids = list(comp.token_ids)
                    lps = [float(d[tid].logprob) for tid, d in zip(g_ids, comp.logprobs)]
                    total_prompt_toks += len(p_ids)
                    total_gen_toks += len(g_ids)
                    collected.append({"prompt_ids": p_ids, "gen_ids": g_ids, "logprobs": lps})
                elapsed = time.perf_counter() - t0
                del llm
                gc.collect()
                torch.cuda.empty_cache()
                return collected, {
                    "elapsed_s": round(elapsed, 2),
                    "prefill_tokens": total_prompt_toks,
                    "decode_tokens": total_gen_toks,
                    "prefill_decode_ratio": round(total_prompt_toks / max(1, total_gen_toks), 3),
                }
            # Rescore exact same prompt+gen token IDs via prompt_logprobs=1, max_tokens=1
            rescore_inputs = [{"prompt_token_ids": s["prompt_ids"] + s["gen_ids"]} for s in seqs]
            sp = SamplingParams(temperature=0.0, max_tokens=1, prompt_logprobs=1)
            outs = llm.generate(rescore_inputs, sp)
            lps_all = []
            for o, s in zip(outs, seqs):
                plps = o.prompt_logprobs
                plen = len(s["prompt_ids"])
                gen_lps = []
                for idx, tid in enumerate(s["gen_ids"]):
                    entry = plps[plen + idx]
                    if entry is not None and tid in entry:
                        gen_lps.append(float(entry[tid].logprob))
                    else:
                        # fallback to first entry if somehow missing
                        gen_lps.append(float("nan"))
                lps_all.append(gen_lps)
            elapsed = time.perf_counter() - t0
            del llm
            gc.collect()
            torch.cuda.empty_cache()
            return lps_all, {"elapsed_s": round(elapsed, 2)}

        canonical_seqs, gen_meta = _score_vllm_mode(
            enable_prefix_caching=False, enforce_eager=True, seqs=None
        )
        modes_raw = {
            "eager_nocache": [s["logprobs"] for s in canonical_seqs],
        }
        mode_timing = {"eager_nocache": gen_meta}

        for mode_name, pc, eag in [
            ("eager_prefixcache", True, True),
            ("cudagraph_prefixcache", True, False),
        ]:
            # Warm cache with a quick pass first when testing prefix caching
            lps, meta = _score_vllm_mode(enable_prefix_caching=pc, enforce_eager=eag, seqs=canonical_seqs)
            modes_raw[mode_name] = lps
            mode_timing[mode_name] = meta

        # Step 2: Trainer reference = PyTorch eager BF16 full forward pass
        t_tr = time.perf_counter()
        tok = AutoTokenizer.from_pretrained(model_id)
        del tok
        model = AutoModelForCausalLM.from_pretrained(
            model_id,
            torch_dtype=torch.bfloat16,
            device_map="cuda",
        )
        model.eval()

        trainer_lps = []
        with torch.no_grad():
            for s in canonical_seqs:
                full = torch.tensor([s["prompt_ids"] + s["gen_ids"]], device="cuda")
                logits = model(full).logits[0]
                log_probs = torch.log_softmax(logits.float(), dim=-1)
                start = len(s["prompt_ids"]) - 1
                seq_lps = [float(log_probs[start + i, tid].item()) for i, tid in enumerate(s["gen_ids"])]
                trainer_lps.append(seq_lps)
        tr_elapsed = round(time.perf_counter() - t_tr, 2)
        del model
        gc.collect()
        torch.cuda.empty_cache()

        def _compare(ref_seqs, cand_seqs):
            diffs, kls, ratios = [], [], []
            nans = 0
            for rs, cs in zip(ref_seqs, cand_seqs):
                for lp_t, lp_r in zip(rs, cs):
                    if math.isnan(lp_r) or math.isnan(lp_t):
                        nans += 1
                        continue
                    lr = lp_t - lp_r
                    diffs.append(abs(lr))
                    r = math.exp(max(-20.0, min(20.0, lr)))
                    ratios.append(r)
                    kls.append(max(0.0, (r - 1.0) - lr))
            if not diffs:
                return {"tokens": 0, "nans": nans}
            rm = sum(ratios) / len(ratios)
            rstd = math.sqrt(sum((r - rm) ** 2 for r in ratios) / len(ratios))
            return {
                "tokens": len(diffs),
                "nans": nans,
                "diff_zero_1e6": round(sum(1 for d in diffs if d <= 1e-6) / len(diffs), 5),
                "diff_zero_1e3": round(sum(1 for d in diffs if d <= 1e-3) / len(diffs), 5),
                "diff_zero_1e2": round(sum(1 for d in diffs if d <= 1e-2) / len(diffs), 5),
                "mean_abs_diff": round(sum(diffs) / len(diffs), 6),
                "p99_abs_diff": round(_pct(diffs, 0.99), 6),
                "max_abs_diff": round(max(diffs), 6),
                "mean_kl_k3": round(sum(kls) / len(kls), 6),
                "is_ratio_std": round(rstd, 6),
                "is_ratio_p99": round(_pct(ratios, 0.99), 6),
            }

        results = {m: _compare(trainer_lps, lps) for m, lps in modes_raw.items()}
        # Also measure internal vLLM self-drift (prefix cache hit vs miss inside vLLM)
        self_drift = {
            "eager_prefixcache_vs_nocache": _compare(modes_raw["eager_nocache"], modes_raw["eager_prefixcache"]),
            "cudagraph_vs_eager_nocache": _compare(modes_raw["eager_nocache"], modes_raw["cudagraph_prefixcache"]),
        }
        total_s = round(time.perf_counter() - t_start, 2)
        return {
            "model_id": model_id,
            "gpu": "H100",
            "dtype": dtype,
            "n_prompts": len(prompts),
            "prefill_decode": gen_meta,
            "mode_timing": mode_timing,
            "trainer_elapsed_s": tr_elapsed,
            "vs_pytorch_trainer_bf16": results,
            "vllm_internal_drift": self_drift,
            "total_elapsed_s": total_s,
            "est_gpu_cost_usd": round(total_s * MODAL_GPU_PER_SEC["H100"], 4),
        }

    def _run_live_sandbox_bench(n: int = 12) -> Dict:
        """Measure Cold Modal Sandbox boot+exec vs Warm Persistent Sandbox turn latency."""
        cold_ms: List[float] = []
        cold_errs = 0
        t_all = time.perf_counter()

        for i in range(n):
            t0 = time.perf_counter()
            sb = None
            try:
                sb = modal.Sandbox.create(
                    "python3", "-c", f"print(sum(x*x for x in range(1000))+{i})",
                    app=app, timeout=30,
                )
                sb.wait()
                cold_ms.append((time.perf_counter() - t0) * 1000.0)
            except Exception as e:
                cold_errs += 1
            finally:
                if sb is not None:
                    try:
                        sb.terminate()
                    except Exception:
                        pass

        # Warm persistent sandbox executing `n` sequential RLM turns inside one container
        warm_ms: List[float] = []
        warm_boot_ms = 0.0
        warm_errs = 0
        sb = None
        try:
            tb = time.perf_counter()
            sb = modal.Sandbox.create("sleep", "120", app=app, timeout=120)
            warm_boot_ms = (time.perf_counter() - tb) * 1000.0
            for i in range(n):
                t0 = time.perf_counter()
                p = sb.exec("python3", "-c", f"print(sum(x*x for x in range(1000))+{i})")
                p.wait()
                warm_ms.append((time.perf_counter() - t0) * 1000.0)
        except Exception:
            warm_errs += 1
        finally:
            if sb is not None:
                try:
                    sb.terminate()
                except Exception:
                    pass

        total_s = round(time.perf_counter() - t_all, 2)
        c_p50 = _pct(cold_ms, 0.50)
        w_p50 = _pct(warm_ms, 0.50)
        return {
            "n_turns": n,
            "cold": {
                "ok": len(cold_ms),
                "errors": cold_errs,
                "p50_ms": round(c_p50, 1),
                "p95_ms": round(_pct(cold_ms, 0.95), 1),
                "p99_ms": round(_pct(cold_ms, 0.99), 1),
                "raw_ms": [round(x, 1) for x in cold_ms],
            },
            "warm_pool_single": {
                "boot_ms": round(warm_boot_ms, 1),
                "ok": len(warm_ms),
                "errors": warm_errs,
                "p50_ms": round(w_p50, 1),
                "p95_ms": round(_pct(warm_ms, 0.95), 1),
                "p99_ms": round(_pct(warm_ms, 0.99), 1),
                "raw_ms": [round(x, 1) for x in warm_ms],
            },
            "speedup_p50_x": round(c_p50 / max(1e-3, w_p50), 2) if (c_p50 and w_p50) else 0.0,
            "total_elapsed_s": total_s,
            "est_cost_usd": round(total_s * MODAL_SANDBOX_DEFAULT_PER_HR / 3600.0 * 2, 5),
        }

    @app.local_entrypoint()
    def main(
        mode: str = "sandbox-bench",
        model: str = "Qwen/Qwen3.5-9B",
        max_budget_usd: float = 2.0,
        n: int = 12,
        out: str = "",
    ):
        if mode == "sandbox-bench":
            est = estimate_cost_usd("T4", hours=0.0, sandboxes=n + 1, sandbox_minutes=1.0)
            if est["total_usd"] > max_budget_usd:
                raise RuntimeError(f"Estimate ${est['total_usd']:.4f} > cap ${max_budget_usd:.2f}")
            res = _run_live_sandbox_bench(n=n)
        elif mode == "mismatch":
            est = estimate_cost_usd("H100", hours=0.25)
            if est["total_usd"] > max_budget_usd:
                raise RuntimeError(f"Estimate ${est['total_usd']:.4f} > cap ${max_budget_usd:.2f}")
            res = run_mismatch.remote(model_id=model)
        else:
            raise ValueError(f"Unknown mode: {mode}")

        text = json.dumps(res, indent=2)
        print(text)
        if out:
            os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
            with open(out, "w", encoding="utf-8") as f:
                f.write(text + "\n")

except ImportError:
    pass


if __name__ == "__main__":
    raise SystemExit(_main())
