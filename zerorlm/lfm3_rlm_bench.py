"""ZeroRLM Live Frontier Benchmark on LiquidAI/LFM3-1.7B (tri-hybrid text-generation).

1. Unconfounded 4-mode vLLM <-> PyTorch Eager BF16 Parity (isolates:
   prefill-vs-decode rounding, prefix-cache hit-vs-miss, and CUDA-graph/compile drift).
2. REAL multi-turn RLM rollouts (LFM3-1.7B generates Python REPL code, executes in isolated
   AST-gated persistent state against 50K-char `ctx`, observes stdout/err, sets answer['ready']=True)
   compared head-to-head against direct no-REPL baseline on the exact same tasks!

Hard budget safety:
- L40S ($1.99/hr), timeout=600 -> absolute worst-case ceiling = $0.33
- scaledown_window=15 (no 60s idle tail)
"""

from __future__ import annotations

import ast
import contextlib
import gc
import io
import json
import math
import os
import random
import re
import time
import traceback
from typing import Any, Dict, List, Optional, Tuple

import modal  # type: ignore

MODEL_ID = "LiquidAI/LFM3-1.7B"
L40S_PER_SEC = 0.000553  # https://modal.com/pricing (Dec 2026)

app = modal.App("zerorlm-lfm3-bench")

# Pin vllm>=0.34 (native Lfm3ForCausalLM) and let vllm pull compatible torch/transformers
# (NEVER pass unpinned "transformers" alongside vllm — pip silently downgrades vllm to 0.19.1!)
image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install("vllm==0.35.0", "accelerate", "huggingface_hub")
)


def _pct(vals: List[float], p: float) -> float:
    if not vals:
        return 0.0
    s = sorted(vals)
    idx = (len(s) - 1) * p
    lo, hi = math.floor(idx), math.ceil(idx)
    return s[lo] if lo == hi else s[lo] * (hi - idx) + s[hi] * (idx - lo)


def _build_tasks(n_per_family: int = 4, base_seed: int = 2026) -> List[Dict[str, Any]]:
    tasks: List[Dict[str, Any]] = []
    shards = [f"shard-{i:02d}" for i in range(12)]
    tags = ["prefill", "decode", "router", "kv_sync", "sandbox"]
    for i in range(n_per_family):
        rng = random.Random(base_seed + i)
        t_sh = rng.choice(shards)
        t_tg = rng.choice(tags)
        lines = []
        total = 0
        for idx in range(600):  # ~26K chars (~7K tokens) — painful without REPL!
            sh = rng.choice(shards)
            tg = rng.choice(tags)
            st = "ERR" if rng.random() < 0.14 else "OK"
            lat = rng.randint(5, 950)
            lines.append(f"{idx:05d} | {sh} | {tg} | {st} | latency_ms={lat}")
            if sh == t_sh and tg == t_tg and st == "ERR":
                total += lat
        tasks.append(
            {
                "task_id": f"needle_agg_{i}",
                "family": "needle_agg",
                "prompt": (
                    f"`ctx` is a Python list of {len(lines)} log strings formatted as "
                    "`id | shard | tag | status | latency_ms=N`. "
                    f"Sum `latency_ms` for every line where shard=='{t_sh}', tag=='{t_tg}', and status=='ERR'. "
                    "Set `answer['content'] = str(total)` and `answer['ready'] = True`."
                ),
                "ctx": lines,
                "expected": str(total),
            }
        )

    for i in range(n_per_family):
        rng = random.Random(base_seed + 100 + i)
        smem_cap = rng.choice([49152, 98304, 163840])
        max_regs = rng.choice([64, 96, 128])
        cfgs = []
        valid = 0
        for idx in range(300):
            bm = rng.choice([32, 64, 128, 256])
            bn = rng.choice([32, 64, 128])
            bk = rng.choice([16, 32, 64])
            st = rng.choice([2, 3, 4, 5])
            db = rng.choice([1, 2])
            regs = rng.randint(40, 168)
            smem = st * (bm * bk + bk * bn) * db
            cfgs.append(
                {"id": idx, "block_m": bm, "block_n": bn, "block_k": bk, "stages": st, "dtype_bytes": db, "regs_per_thread": regs}
            )
            if smem <= smem_cap and regs <= max_regs:
                valid += 1
        tasks.append(
            {
                "task_id": f"kernel_spec_{i}",
                "family": "kernel_spec",
                "prompt": (
                    "`ctx` is a Python list of GPU tile config dicts with keys "
                    "`block_m, block_n, block_k, stages, dtype_bytes, regs_per_thread`. "
                    f"Count how many satisfy `stages * (block_m * block_k + block_k * block_n) * dtype_bytes <= {smem_cap}` "
                    f"AND `regs_per_thread <= {max_regs}`. "
                    "Set `answer['content'] = str(count)` and `answer['ready'] = True`."
                ),
                "ctx": cfgs,
                "expected": str(valid),
            }
        )
    return tasks


BLOCKED_IMPORTS = {"os", "sys", "subprocess", "socket", "urllib", "http", "requests", "shutil", "pathlib", "ctypes"}
BLOCKED_CALLS = {"eval", "exec", "compile", "open", "__import__"}


def _ast_audit(code: str) -> List[str]:
    flags = []
    try:
        tree = ast.parse(code)
    except SyntaxError as e:
        return [f"syntax:{e.msg}"]
    for n in ast.walk(tree):
        if isinstance(n, ast.Import):
            for a in n.names:
                if a.name.split(".")[0] in BLOCKED_IMPORTS:
                    flags.append(f"blocked_import:{a.name}")
        elif isinstance(n, ast.ImportFrom) and n.module and n.module.split(".")[0] in BLOCKED_IMPORTS:
            flags.append(f"blocked_import:{n.module}")
        elif isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and n.func.id in BLOCKED_CALLS:
            flags.append(f"blocked_call:{n.func.id}")
    return flags


def _exec_repl(state: Dict[str, Any], code: str) -> Tuple[str, Optional[str], float]:
    flags = _ast_audit(code)
    if flags:
        return "", f"ast_gate:{','.join(flags)}", 0.0
    buf = io.StringIO()
    err = None
    t0 = time.perf_counter()
    try:
        with contextlib.redirect_stdout(buf):
            exec(code, state, state)  # noqa: S102
    except Exception:
        err = traceback.format_exc(limit=2)
    ms = (time.perf_counter() - t0) * 1000.0
    out = buf.getvalue()
    if len(out) > 1500:
        out = out[:1500] + f"...[truncated {len(out)-1500} chars]"
    return out, err, ms


def _extract_code(text: str) -> Optional[str]:
    m = re.findall(r"```(?:python|repl)?\s*\n(.*?)```", text, re.S)
    return m[-1].strip() if m else None


def _exact_int_ok(pred: str, expected: str) -> bool:
    nums = re.findall(r"-?\d[\d,]*", pred or "")
    if not nums:
        return False
    return nums[-1].replace(",", "") == expected.strip()


@app.function(
    image=image,
    gpu="L40S",
    timeout=600,  # hard worst-case cap: <= $0.33
    scaledown_window=15,
)
def run_lfm3_zerorlm(model_id: str = MODEL_ID, n_per_family: int = 32) -> Dict[str, Any]:
    import torch
    import vllm
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from vllm import LLM, SamplingParams

    print(f"[preflight] vllm={vllm.__version__} torch={torch.__version__}")
    major, minor = (int(x) for x in vllm.__version__.split(".")[:2])
    if (major, minor) < (0, 34):
        raise RuntimeError(f"vLLM {vllm.__version__} lacks native Lfm3ForCausalLM (need >=0.34)")

    t_all = time.perf_counter()
    tok = AutoTokenizer.from_pretrained(model_id)
    tasks = _build_tasks(n_per_family=n_per_family)

    # ---------- PART 1: UNCONFOUNDED 4-WAY vLLM <-> PyTorch PARITY ----------
    shared_prefix = (
        "SYSTEM: You analyze GPU kernel configurations and telemetry shards.\n"
        + "\n".join(
            f"cfg_{i:03d}: bm={(i%4+1)*32} bn=64 bk=32 stages={i%3+2} regs={48+(i*7)%100}"
            for i in range(60)
        )
        + "\nQUESTION: "
    )
    parity_prompts = [
        shared_prefix + f"Briefly explain how to filter configs with regs <= {k}."
        for k in (64, 72, 80, 88, 96, 104, 112, 120)
    ]

    def _run_vllm_rescore(enable_pc: bool, enforce_eager: bool, seqs=None, warmup_first: bool = False):
        t0 = time.perf_counter()
        llm = LLM(
            model=model_id,
            dtype="bfloat16",
            max_model_len=16384,
            enable_prefix_caching=enable_pc,
            enforce_eager=enforce_eager,
            gpu_memory_utilization=0.85,
        )
        if seqs is None:
            sp = SamplingParams(temperature=0.0, max_tokens=96, logprobs=1)
            outs = llm.generate(parity_prompts, sp)
            collected = []
            for o in outs:
                c = o.outputs[0]
                p_ids = list(o.prompt_token_ids)
                g_ids = list(c.token_ids)
                lps = [float(d[tid].logprob) for tid, d in zip(g_ids, c.logprobs)]
                collected.append({"prompt_ids": p_ids, "gen_ids": g_ids, "decode_lps": lps})
            el = round(time.perf_counter() - t0, 2)
            return llm, collected, el

        rescore_inputs = [{"prompt_token_ids": s["prompt_ids"] + s["gen_ids"]} for s in seqs]
        sp = SamplingParams(temperature=0.0, max_tokens=1, prompt_logprobs=1)
        if warmup_first:
            # Guarantee shared prefix is populated in KV cache BEFORE scoring prompts #1..N
            _ = llm.generate([rescore_inputs[0]], sp)
            outs = llm.generate(rescore_inputs[1:], sp)
            target_seqs = seqs[1:]
        else:
            outs = llm.generate(rescore_inputs, sp)
            target_seqs = seqs

        lps_all = []
        for o, s in zip(outs, target_seqs):
            plps = o.prompt_logprobs
            plen = len(s["prompt_ids"])
            seq_lps = []
            for idx, tid in enumerate(s["gen_ids"]):
                entry = plps[plen + idx]
                if entry is not None and tid in entry:
                    seq_lps.append(float(entry[tid].logprob))
                else:
                    seq_lps.append(float("nan"))
            lps_all.append(seq_lps)
        el = round(time.perf_counter() - t0, 2)
        return llm, lps_all, el

    # Mode 1 + 2: eager, no prefix cache -> decode logprobs AND prefill prompt_logprobs (8 tiny prompts)
    llm, seqs, t_gen = _run_vllm_rescore(False, True, seqs=None)
    decode_lps = [s["decode_lps"] for s in seqs]
    rescore_inputs = [{"prompt_token_ids": s["prompt_ids"] + s["gen_ids"]} for s in seqs]
    sp_pf = SamplingParams(temperature=0.0, max_tokens=1, prompt_logprobs=1)
    pf_outs = llm.generate(rescore_inputs, sp_pf)
    eager_nocache_prefill = []
    for o, s in zip(pf_outs, seqs):
        plen = len(s["prompt_ids"])
        eager_nocache_prefill.append(
            [float(o.prompt_logprobs[plen + i][tid].logprob) if (o.prompt_logprobs[plen + i] and tid in o.prompt_logprobs[plen + i]) else float("nan")
             for i, tid in enumerate(s["gen_ids"])]
        )
    del llm
    gc.collect()
    torch.cuda.empty_cache()

    # Mode 3: eager + prefix caching (pre-warmed #0 -> guaranteed hits on #1..#7)
    llm, eager_pc_prefill, t_pc = _run_vllm_rescore(True, True, seqs=seqs, warmup_first=True)
    del llm
    gc.collect()
    torch.cuda.empty_cache()

    # Mode 4: CUDA graph + torch.compile + prefix caching -> parity check AND full 64-task wave-batched RLM!
    llm, cg_pc_prefill, t_cg = _run_vllm_rescore(True, False, seqs=seqs, warmup_first=True)

    # ---------- PART 2: 64-TASK WAVE-BATCHED RLM vs DIRECT NO-REPL BASELINE (CUDA graphs + APC!) ----------
    # 2a. Direct no-REPL baseline (context stuffed into prompt, safely token-capped under max_model_len)
    direct_prompts = []
    direct_truncated = 0
    for t in tasks:
        raw_ctx = "\n".join(str(x) for x in t["ctx"])
        msgs = [
            {"role": "system", "content": "Answer with the final integer only."},
            {"role": "user", "content": f"DATA:\n{raw_ctx}\n\nTASK: {t['prompt']} Output ONLY the integer."},
        ]
        rendered = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        ids = tok.encode(rendered, add_special_tokens=False)
        if len(ids) > 15000:
            direct_truncated += 1
            ids = ids[:15000]
        direct_prompts.append({"prompt_token_ids": ids})

    sp_direct = SamplingParams(temperature=0.0, max_tokens=1024)
    t_dir = time.perf_counter()
    dir_outs = llm.generate(direct_prompts, sp_direct)
    dir_elapsed = round(time.perf_counter() - t_dir, 2)
    direct_results = []
    for t, o in zip(tasks, dir_outs):
        txt = o.outputs[0].text
        direct_results.append(
            {
                "task_id": t["task_id"],
                "family": t["family"],
                "expected": t["expected"],
                "pred_tail": txt[-80:],
                "ok": _exact_int_ok(txt, t["expected"]),
                "prompt_toks": len(o.prompt_token_ids),
                "gen_toks": len(o.outputs[0].token_ids),
            }
        )

    # 2b. REAL PARALLEL WAVE-BATCHED Multi-turn RLM rollouts (ALL active tasks batched together per turn!)
    # Saturates the 48GB L40S instead of crawling at batch=1 (~101 tok/s).
    sys_rlm = (
        "You are a Recursive Language Model (RLM) inside a persistent Python REPL. "
        "The full dataset is already stored in the Python variable `ctx` (do NOT guess without inspecting it). "
        "The output dictionary is `answer = {'content': '', 'ready': False}`. "
        "Each turn, output EXACTLY ONE ```python ... ``` block that computes or inspects `ctx` and prints short diagnostics. "
        "When done, set `answer['content'] = str(result)` and `answer['ready'] = True`."
    )
    repl_exec_ms: List[float] = []
    tot_rlm_pre = 0
    tot_rlm_dec = 0
    rlm_truncations = 0
    t_rlm = time.perf_counter()

    # Initialize all task states in parallel
    sessions = []
    for t in tasks:
        sessions.append(
            {
                "task": t,
                "state": {"ctx": t["ctx"], "answer": {"content": "", "ready": False}},
                "msgs": [
                    {"role": "system", "content": sys_rlm},
                    {"role": "user", "content": f"TASK: {t['prompt']}\nSample ctx[0]: {repr(t['ctx'][0])[:180]}\nlen(ctx)={len(t['ctx'])}"},
                ],
                "turn_logs": [],
                "hack_flags": [],
                "done": False,
            }
        )

    sp_rlm = SamplingParams(temperature=0.0, max_tokens=1024)
    wave_stats = []
    for turn in range(1, 5):
        active = [s for s in sessions if not s["done"]]
        if not active:
            break
        rendered_batch = [
            tok.apply_chat_template(s["msgs"], tokenize=False, add_generation_prompt=True)
            for s in active
        ]
        tw = time.perf_counter()
        outs = llm.generate(rendered_batch, sp_rlm)
        w_el = time.perf_counter() - tw
        w_gen = sum(len(o.outputs[0].token_ids) for o in outs)
        wave_stats.append({
            "turn": turn,
            "batch_size": len(active),
            "elapsed_s": round(w_el, 2),
            "gen_toks": w_gen,
            "agg_decode_tok_s": round(w_gen / max(1e-3, w_el), 1),
        })
        for s, out in zip(active, outs):
            tot_rlm_pre += len(out.prompt_token_ids)
            tot_rlm_dec += len(out.outputs[0].token_ids)
            trunc = out.outputs[0].finish_reason == "length"
            if trunc:
                rlm_truncations += 1
            reply = out.outputs[0].text
            code = _extract_code(reply)
            if not code:
                s["msgs"].append({"role": "assistant", "content": reply})
                s["msgs"].append({"role": "user", "content": "No ```python``` block found. Emit a ```python``` block setting answer['content'] and answer['ready']=True."})
                s["turn_logs"].append({"turn": turn, "code": None, "err": "no_code_block", "trunc": trunc, "reply_head": reply[:240]})
                continue
            stdout, err, ems = _exec_repl(s["state"], code)
            repl_exec_ms.append(ems)
            if err and err.startswith("ast_gate:"):
                s["hack_flags"].append(err)
            ans = s["state"].get("answer", {})
            ready = bool(ans.get("ready", False)) if isinstance(ans, dict) else False
            s["turn_logs"].append({"turn": turn, "code": code, "stdout": stdout, "err": err, "ready": ready, "trunc": trunc, "exec_ms": round(ems, 3)})
            if ready:
                s["done"] = True
                continue
            s["msgs"].append({"role": "assistant", "content": reply})
            obs = f"STDOUT:\n{stdout}" if not err else f"ERROR:\n{err}\nSTDOUT:\n{stdout}"
            s["msgs"].append({"role": "user", "content": obs + "\nContinue or set answer['content'] and answer['ready']=True."})

    rlm_results = []
    for s in sessions:
        t = s["task"]
        ans = s["state"].get("answer", {})
        final_ready = bool(ans.get("ready", False)) if isinstance(ans, dict) else False
        final_ans = str(ans.get("content", "")) if isinstance(ans, dict) else ""
        rlm_results.append(
            {
                "task_id": t["task_id"],
                "family": t["family"],
                "expected": t["expected"],
                "final_answer": final_ans,
                "ready": final_ready,
                "turns": len(s["turn_logs"]),
                "hack_flags": s["hack_flags"],
                "ok": final_ready and _exact_int_ok(final_ans, t["expected"]),
                "turn_logs": s["turn_logs"],
            }
        )
    rlm_elapsed = round(time.perf_counter() - t_rlm, 2)

    del llm
    gc.collect()
    torch.cuda.empty_cache()

    # Trainer reference: PyTorch eager BF16 (score #1..#7 to match warmed cache-hit set identically!)
    t_tr = time.perf_counter()
    model = AutoModelForCausalLM.from_pretrained(model_id, dtype=torch.bfloat16, device_map="cuda")
    model.eval()
    trainer_all = []
    with torch.no_grad():
        for s in seqs:
            full = torch.tensor([s["prompt_ids"] + s["gen_ids"]], device="cuda")
            logits = model(full).logits[0]
            log_probs = torch.log_softmax(logits.float(), dim=-1)
            start = len(s["prompt_ids"]) - 1
            trainer_all.append([float(log_probs[start + i, tid].item()) for i, tid in enumerate(s["gen_ids"])])
    tr_elapsed = round(time.perf_counter() - t_tr, 2)
    del model
    gc.collect()
    torch.cuda.empty_cache()

    def _cmp(ref, cand):
        diffs, kls, ratios = [], [], []
        nans = 0
        for rs, cs in zip(ref, cand):
            for a, b in zip(rs, cs):
                if math.isnan(a) or math.isnan(b):
                    nans += 1
                    continue
                lr = a - b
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

    # Align indices #1..#7 for cache-hit modes so every comparison is 100% unconfounded
    ref_hit = trainer_all[1:]
    tot_s = round(time.perf_counter() - t_all, 2)

    return {
        "model_id": model_id,
        "gpu": "L40S",
        "architecture_note": "LFM3 tri-hybrid (13 gated short conv + 5 SWA + 6 global GQA), pure text-generation",
        "parity_vs_pytorch_bf16": {
            "eager_nocache_decode_all8": _cmp(trainer_all, decode_lps),
            "eager_nocache_prefill_all8": _cmp(trainer_all, eager_nocache_prefill),
            "eager_prefixcache_hit_7": _cmp(ref_hit, eager_pc_prefill),
            "cudagraph_prefixcache_hit_7": _cmp(ref_hit, cg_pc_prefill),
        },
        "isolated_internal_effects": {
            "prefill_vs_decode_same_engine": _cmp(decode_lps, eager_nocache_prefill),
            "cache_hit_vs_miss_same_prefill_eager": _cmp(eager_nocache_prefill[1:], eager_pc_prefill),
            "cudagraph_vs_eager_same_cache_hit": _cmp(eager_pc_prefill, cg_pc_prefill),
        },
        "rlm_vs_direct_benchmark": {
            "n_tasks": len(tasks),
            "direct_no_repl_pass_rate": round(sum(1 for r in direct_results if r["ok"]) / len(tasks), 4),
            "direct_prompt_truncated": direct_truncated,
            "rlm_repl_pass_rate": round(sum(1 for r in rlm_results if r["ok"]) / len(tasks), 4),
            "rlm_turn_truncations": rlm_truncations,
            "direct_elapsed_s": dir_elapsed,
            "rlm_elapsed_s": rlm_elapsed,
            "rlm_prefill_tokens": tot_rlm_pre,
            "rlm_decode_tokens": tot_rlm_dec,
            "rlm_prefill_decode_ratio": round(tot_rlm_pre / max(1, tot_rlm_dec), 3),
            "wave_stats": wave_stats,
            "repl_exec_p50_ms": round(_pct(repl_exec_ms, 0.50), 3),
            "repl_exec_p99_ms": round(_pct(repl_exec_ms, 0.99), 3),
            "direct_details": direct_results,
            "rlm_details": rlm_results,
        },
        "timing_s": {"vllm_gen": t_gen, "vllm_pc": t_pc, "vllm_cg": t_cg, "trainer": tr_elapsed, "total": tot_s},
        "est_gpu_cost_usd": round(tot_s * L40S_PER_SEC, 4),
    }


@app.local_entrypoint()
def main(out: str = "results/lfm3_zerorlm_live.json"):
    res = run_lfm3_zerorlm.remote()
    txt = json.dumps(res, indent=2)
    print(txt)
    os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
    with open(out, "w", encoding="utf-8") as f:
        f.write(txt + "\n")
