"""ZeroRLM v3 — Scaled Full-Param Persistent RLVR + 2-Turn REPL Self-Correction on Official Benchmarks.

Hard budget ceiling: timeout=3600s on H100 SXM5 ($0.001192/s <= $4.29, strictly under $5.00 cap!).
Expected runtime: ~35-42 min (~$2.50-$3.00).

Upgrades over v2 (results/oolong_v2_train.json):
  1. Scorer Bug #3 fixed: canonical ANSWER_TYPE.MONTH_YEAR normalization (Feb 2022 / 02/2022 / 2022-02 / Month:).
  2. Starts from Stage-1 checkpoint `zerorlm-artifacts:/lfm3-1.7b-zerorlm-oolong-v2` (fallback to base if absent),
     while keeping frozen BASE `LiquidAI/LFM3-1.7B` as the Schulman k3 KL reference anchor (beta_kl=0.015).
  3. Uses ALL oolong-synth `validation` rows (<=65536 ctx_len, spam + trec_coarse — zero test leakage!) with
     2x oversampling on weak buckets (`MONTH_YEAR`, `DATE`, `COMPARISON`).
  4. 6 rounds x 72 prompts x G=8 = 3,456 on-policy rollouts (~65-72 persistent CPU-offloaded AdamW steps, lr=2.5e-6).
  5. Evaluates BOTH Turn-1 (apples-to-apples vs v2!) AND Turn-2 (real isolated REPL traceback self-correction!)
     on:
       - Exact `seed=9000` `n=144` subset (100% identical tasks to v2)
       - Larger `n=300` cross-domain `oolong-synth` `test` (SE ≈ ±2.8%, base vs v3 apples-to-apples!)
       - ALL 378 `evalplus/mbppplus` problems (OOD coding guard!)
"""

from __future__ import annotations

import gc
import json
import math
import os
import random
import shutil
import time
from typing import Any, Dict, List, Optional, Tuple

import modal  # type: ignore

MODEL_ID = "LiquidAI/LFM3-1.7B"
STAGE1_VOL_PATH = "/artifacts/lfm3-1.7b-zerorlm-oolong-v2"
STAGE2_VOL_PATH = "/artifacts/lfm3-1.7b-zerorlm-oolong-v3"
H100_PER_SEC = 0.001192  # https://modal.com/pricing (Dec 2026)

app = modal.App("zerorlm-oolong-v3")
artifacts_vol = modal.Volume.from_name("zerorlm-artifacts", create_if_missing=True)

# Exact same pip_install line as oolong_rlvr.py to guarantee 100% cached image hit (0s rebuild!)
image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install("vllm==0.35.0", "accelerate", "huggingface_hub", "datasets")
    .add_local_file(
        os.path.join(os.path.dirname(__file__), "oolong_scorer.py"),
        "/root/oolong_scorer.py",
    )
)

SYS_RLM = (
    "You are a Recursive Language Model (RLM) operating inside a Python REPL. "
    "The full dataset text is ALREADY loaded in the Python string variable `ctx`. "
    "NEVER copy or hardcode lines from `ctx` into your Python code! "
    "Parse `ctx.splitlines()` dynamically (data lines look like `Date: ... || User: ... || Instance: ... || Label: ...`). "
    "Output dict: `answer = {'content': '', 'ready': False}`. "
    "For month/year questions, output exact format requested (e.g. `February 2022`). "
    "For date questions, output exact format `Date: MM/DD/YYYY`. "
    "For comparison questions, double-check counts carefully before choosing more common / less common / same frequency. "
    "Think concisely, write ONE complete ```python ... ``` block that computes the exact answer from `ctx`, "
    "sets `answer['content'] = str(final_answer)` and `answer['ready'] = True`, and stops immediately."
)

SYS_MBPP = (
    "Write a single complete, correct Python solution in one ```python ... ``` block "
    "matching the exact function name and signature described."
)


def _stratified_sample(rows: List[Dict[str, Any]], n_total: int, seed: int, max_ctx_len: int = 32768) -> List[Dict[str, Any]]:
    filtered = [r for r in rows if int(r.get("context_len", 0)) <= max_ctx_len and r.get("context_window_text_with_labels")]
    buckets: Dict[Tuple[int, str], List[Dict[str, Any]]] = {}
    for r in filtered:
        key = (int(r["context_len"]), str(r.get("answer_type", "")))
        buckets.setdefault(key, []).append(r)
    rng = random.Random(seed)
    for vals in buckets.values():
        rng.shuffle(vals)
    keys = sorted(buckets.keys())
    picked: List[Dict[str, Any]] = []
    idx = 0
    while len(picked) < n_total:
        progressed = False
        for k in keys:
            if idx < len(buckets[k]):
                picked.append(buckets[k][idx])
                progressed = True
                if len(picked) >= n_total:
                    break
        if not progressed:
            break
        idx += 1
    return picked


def _build_weighted_train_pool(rows: List[Dict[str, Any]], max_ctx_len: int = 65536, seed: int = 123) -> List[Dict[str, Any]]:
    """Use ALL validation rows <= max_ctx_len, oversampling weak buckets 2x (zero test leakage!)."""
    pool: List[Dict[str, Any]] = []
    weak_tags = ("MONTH_YEAR", "DATE", "COMPARISON")
    for r in rows:
        if int(r.get("context_len", 0)) > max_ctx_len or not r.get("context_window_text_with_labels"):
            continue
        pool.append(r)
        if any(tag in str(r.get("answer_type", "")).upper() for tag in weak_tags):
            pool.append(r)
    rng = random.Random(seed)
    rng.shuffle(pool)
    return pool


def _render_rlm_prompt(tok, row: Dict[str, Any]) -> str:
    txt = row["context_window_text_with_labels"]
    preview_lines = txt.splitlines()[:10]
    preview = "\n".join(preview_lines)
    if len(preview) > 1400:
        preview = preview[:1400] + "\n..."
    user_msg = (
        f"Question: {row['question']}\n\n"
        f"`ctx` info: len(ctx)={len(txt)} chars, {len(txt.splitlines())} lines.\n"
        f"First lines of `ctx`:\n{preview}\n\n"
        "Write one Python block to compute the exact answer from `ctx` and assign `answer['content']` and `answer['ready'] = True`."
    )
    msgs = [{"role": "system", "content": SYS_RLM}, {"role": "user", "content": user_msg}]
    return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=True)


def _render_turn2_prompt(tok, row: Dict[str, Any], prev_text: str, prev_res: Dict[str, Any]) -> str:
    txt = row["context_window_text_with_labels"]
    preview = "\n".join(txt.splitlines()[:10])[:1000]
    # Keep concise excerpt of turn-1 code (never blow context!)
    prev_tail = (prev_text.split("</think>")[-1] if "</think>" in prev_text else prev_text)[-1200:]
    err_info = prev_res.get("error") or prev_res.get("status")
    stdout_info = (prev_res.get("stdout") or "")[:300]
    user_msg = (
        f"Question: {row['question']}\n\n"
        f"`ctx` info: len(ctx)={len(txt)} chars, {len(txt.splitlines())} lines.\n"
        f"First lines of `ctx`:\n{preview}\n\n"
        f"Your previous Python code failed with `{prev_res['status']}`: `{err_info}`.\n"
        f"Stdout: `{stdout_info}`\n"
        f"Previous attempt excerpt:\n{prev_tail}\n\n"
        "Fix the bug in ONE complete ```python ... ``` block using `ctx`, set `answer['content'] = str(final_answer)` and `answer['ready'] = True`, and stop."
    )
    msgs = [{"role": "system", "content": SYS_RLM}, {"role": "user", "content": user_msg}]
    return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=True)


def _render_mbpp_prompt(tok, row: Dict[str, Any]) -> str:
    tests_preview = "\n".join(row.get("test_list", [])[:1])
    user_msg = f"{row['prompt']}\n\nExample assertion:\n{tests_preview}"
    msgs = [{"role": "system", "content": SYS_MBPP}, {"role": "user", "content": user_msg}]
    return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)


def _summarize(details: List[Dict[str, Any]], elapsed_s: float, tok_sum: int, label: str) -> Dict[str, Any]:
    n = max(1, len(details))
    by_atype: Dict[str, List[float]] = {}
    by_len: Dict[str, List[float]] = {}
    by_err: Dict[str, int] = {}
    for d in details:
        by_atype.setdefault(str(d["atype"]), []).append(d["official_score"])
        by_len.setdefault(str(d["ctx_len"]), []).append(d["official_score"])
        by_err[d["status"]] = by_err.get(d["status"], 0) + 1
    return {
        "label": label,
        "n_tasks": len(details),
        "official_mean_score": round(sum(d["official_score"] for d in details) / n, 4),
        "exact_pass_rate": round(sum(int(d["exact"]) for d in details) / n, 4),
        "exact_correct": sum(int(d["exact"]) for d in details),
        "truncation_rate": round(sum(int(d["trunc"]) for d in details) / n, 4),
        "syntax_err_rate": round(sum(1 for d in details if d["status"] == "syntax_error") / n, 4),
        "policy_hack_rate": round(sum(1 for d in details if d["status"] == "policy_hack") / n, 4),
        "runtime_err_rate": round(sum(1 for d in details if d["status"] == "runtime_error") / n, 4),
        "not_ready_rate": round(sum(1 for d in details if d["status"] in ("not_ready", "no_code")) / n, 4),
        "status_counts": by_err,
        "mean_gen_tokens": round(tok_sum / n, 1),
        "agg_decode_tok_s": round(tok_sum / max(1e-3, elapsed_s), 1),
        "elapsed_s": round(elapsed_s, 2),
        "by_answer_type": {k: round(sum(v) / len(v), 4) for k, v in sorted(by_atype.items())},
        "by_context_len": {k: round(sum(v) / len(v), 4) for k, v in sorted(by_len.items(), key=lambda x: int(x[0]))},
        "sample_failures": [
            {k: d[k] for k in ("id", "ctx_len", "atype", "status", "trunc", "pred", "gold", "err", "toks")}
            for d in details if not d["exact"]
        ][:10],
    }


@app.function(
    image=image,
    gpu="H100",
    memory=65536,
    volumes={"/artifacts": artifacts_vol},
    timeout=3600,  # hard ceiling <= $4.29 (strictly under user's $5.00 cap!)
    scaledown_window=15,
    env={"PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True"},
)
def run_oolong_v3(
    rounds: int = 6,
    prompts_per_round: int = 72,
    group_size: int = 8,
    groups_per_step: int = 6,
    lr: float = 2.5e-6,
    beta_kl: float = 0.015,
    max_tokens_train: int = 4096,
    max_tokens_eval: int = 6144,
    max_ctx_len_train: int = 65536,
    max_ctx_len_eval: int = 32768,
    micro_batch_size: int = 2,
    seed: int = 123,
) -> Dict[str, Any]:
    import sys
    sys.path.insert(0, "/root")
    import torch
    import vllm
    from datasets import load_dataset
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from vllm import LLM, SamplingParams
    from oolong_scorer import (
        extract_python_code,
        exec_repl_safe,
        parse_oolong_gold,
        score_mbpp_solution,
        score_oolong_answer,
    )

    t0_all = time.perf_counter()
    init_ckpt = STAGE1_VOL_PATH if os.path.exists(STAGE1_VOL_PATH) else MODEL_ID
    print(f"[start v3] vllm={vllm.__version__} init_ckpt={init_ckpt} ref_ckpt={MODEL_ID} rounds={rounds} ppr={prompts_per_round}")

    tok = AutoTokenizer.from_pretrained(MODEL_ID)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    pad_id = int(tok.pad_token_id)

    cache_dir = "/artifacts/hf_datasets"
    oo_val = list(load_dataset("oolongbench/oolong-synth", split="validation", cache_dir=cache_dir))
    oo_test = list(load_dataset("oolongbench/oolong-synth", split="test", cache_dir=cache_dir))
    mbpp = list(load_dataset("evalplus/mbppplus", split="test", cache_dir=cache_dir))

    # Inspect real MONTH_YEAR samples from validation so format is 100% verified in logs!
    my_samples = [
        {"id": r["id"], "ans": str(r["answer"]), "q": r["question"][:220]}
        for r in oo_val if "MONTH_YEAR" in str(r.get("answer_type", ""))
    ][:3]
    print("[month_year samples]", json.dumps(my_samples))

    train_pool = _build_weighted_train_pool(oo_val, max_ctx_len=max_ctx_len_train, seed=seed)
    eval_144 = _stratified_sample(oo_test, n_total=144, seed=9000, max_ctx_len=max_ctx_len_eval)
    eval_300 = _stratified_sample(oo_test, n_total=300, seed=9000, max_ctx_len=max_ctx_len_eval)
    print(f"[pools] weighted_train={len(train_pool)} (from {len(oo_val)} val) eval_144={len(eval_144)} eval_300={len(eval_300)} mbpp+={len(mbpp)}")

    def _make_llm(ckpt: str):
        return LLM(
            model=ckpt,
            dtype="bfloat16",
            max_model_len=16384,
            enable_prefix_caching=False,
            enforce_eager=True,
            gpu_memory_utilization=0.85,
        )

    def _eval_oolong_2turn(llm, rows: List[Dict[str, Any]], label_prefix: str) -> Tuple[Dict[str, Any], Dict[str, Any]]:
        prompts_t1 = [_render_rlm_prompt(tok, r) for r in rows]
        sp = SamplingParams(temperature=0.1, top_k=50, repetition_penalty=1.08, max_tokens=max_tokens_eval, seed=9000)
        t0 = time.perf_counter()
        outs_t1 = llm.generate(prompts_t1, sp)
        el_t1 = time.perf_counter() - t0
        details_t1: List[Dict[str, Any]] = []
        tok_t1 = 0
        retry_items: List[Tuple[int, Dict[str, Any], str, Dict[str, Any]]] = []

        for idx, (r, o) in enumerate(zip(rows, outs_t1)):
            c = o.outputs[0]
            tok_t1 += len(c.token_ids)
            trunc = c.finish_reason == "length"
            code = extract_python_code(c.text)
            if not code:
                res = {"status": "no_code", "error": "no_code", "ready": False, "content": "", "stdout": ""}
                sc, exact = 0.0, False
            else:
                res = exec_repl_safe(r["context_window_text_with_labels"], code, timeout_s=3)
                if res["ready"]:
                    sc, exact = score_oolong_answer(res["content"], r["answer"], r["answer_type"])
                else:
                    sc, exact = 0.0, False
            d = {
                "id": r["id"], "ctx_len": r["context_len"], "atype": r["answer_type"],
                "status": res["status"], "trunc": trunc, "official_score": sc, "exact": exact,
                "pred": (res["content"] if res["ready"] else "")[:120],
                "gold": parse_oolong_gold(r["answer"]), "err": (res["error"] or "")[:120], "toks": len(c.token_ids),
            }
            details_t1.append(d)
            if res["status"] in ("syntax_error", "runtime_error", "not_ready", "no_code", "timeout"):
                retry_items.append((idx, r, c.text, res))

        sum_t1 = _summarize(details_t1, el_t1, tok_t1, f"{label_prefix}_turn1")

        # Turn-2 isolated REPL traceback self-correction ONLY for execution/format failures!
        details_t2 = [dict(d) for d in details_t1]
        tok_t2 = tok_t1
        el_t2 = el_t1
        fixed_n = 0
        if retry_items:
            p_t2 = [_render_turn2_prompt(tok, r, prev_txt, prev_res) for _, r, prev_txt, prev_res in retry_items]
            sp2 = SamplingParams(temperature=0.1, top_k=50, repetition_penalty=1.08, max_tokens=max_tokens_eval, seed=9001)
            t2_start = time.perf_counter()
            outs_t2 = llm.generate(p_t2, sp2)
            el_t2 += time.perf_counter() - t2_start
            for (idx, r, _, _), o2 in zip(retry_items, outs_t2):
                c2 = o2.outputs[0]
                tok_t2 += len(c2.token_ids)
                trunc2 = c2.finish_reason == "length"
                code2 = extract_python_code(c2.text)
                if not code2:
                    continue
                res2 = exec_repl_safe(r["context_window_text_with_labels"], code2, timeout_s=3)
                if res2["ready"]:
                    sc2, exact2 = score_oolong_answer(res2["content"], r["answer"], r["answer_type"])
                    if exact2 and not details_t2[idx]["exact"]:
                        fixed_n += 1
                    details_t2[idx] = {
                        "id": r["id"], "ctx_len": r["context_len"], "atype": r["answer_type"],
                        "status": res2["status"], "trunc": trunc2, "official_score": sc2, "exact": exact2,
                        "pred": res2["content"][:120], "gold": parse_oolong_gold(r["answer"]),
                        "err": (res2["error"] or "")[:120], "toks": details_t1[idx]["toks"] + len(c2.token_ids),
                    }
        sum_t2 = _summarize(details_t2, el_t2, tok_t2, f"{label_prefix}_turn2_rlm")
        sum_t2["turn2_retried"] = len(retry_items)
        sum_t2["turn2_fixed_to_exact"] = fixed_n
        return sum_t1, sum_t2

    def _eval_mbpp(llm, label: str) -> Dict[str, Any]:
        prompts = [_render_mbpp_prompt(tok, r) for r in mbpp]
        sp = SamplingParams(temperature=0.1, top_k=50, repetition_penalty=1.05, max_tokens=1024, seed=9000)
        t0 = time.perf_counter()
        outs = llm.generate(prompts, sp)
        el = time.perf_counter() - t0
        passed = trunc_n = tok_sum = 0
        errs: Dict[str, int] = {}
        for r, o in zip(mbpp, outs):
            c = o.outputs[0]
            tok_sum += len(c.token_ids)
            if c.finish_reason == "length":
                trunc_n += 1
            code = extract_python_code(c.text)
            ok, msg = score_mbpp_solution(code, r["test_list"], r.get("test_imports"), timeout_s=3)
            if ok:
                passed += 1
            else:
                k = msg.split(":")[0]
                errs[k] = errs.get(k, 0) + 1
        n = len(mbpp)
        return {
            "label": label, "n_tasks": n, "pass_at_1": round(passed / n, 4), "passed": passed,
            "truncation_rate": round(trunc_n / n, 4), "mean_gen_tokens": round(tok_sum / n, 1),
            "agg_decode_tok_s": round(tok_sum / max(1e-3, el), 1), "elapsed_s": round(el, 2), "error_breakdown": errs,
        }

    # 1. Establish exact apples-to-apples BASELINE on n=300 (fixed MONTH_YEAR scorer + Turn-1 & Turn-2!)
    llm_base = _make_llm(MODEL_ID)
    base300_t1, base300_t2 = _eval_oolong_2turn(llm_base, eval_300, "base_oolong300")
    base_mbpp = _eval_mbpp(llm_base, "base_mbppplus_all378")
    print("[base300 t1]", json.dumps({k: v for k, v in base300_t1.items() if k != "sample_failures"}))
    print("[base300 t2]", json.dumps({k: v for k, v in base300_t2.items() if k != "sample_failures"}))
    print("[base mbpp+]", json.dumps(base_mbpp))
    del llm_base
    gc.collect()
    torch.cuda.empty_cache()

    def _compute_token_lps(model, seq_list: List[Tuple[List[int], List[int]]], mb: int) -> List[torch.Tensor]:
        out_lps: List[torch.Tensor] = []
        model.eval()
        with torch.no_grad():
            for i in range(0, len(seq_list), mb):
                chunk = seq_list[i : i + mb]
                max_l = max(len(p) + len(g) for p, g in chunk)
                inp = torch.full((len(chunk), max_l), pad_id, dtype=torch.long, device="cuda")
                attn = torch.zeros((len(chunk), max_l), dtype=torch.long, device="cuda")
                for b, (p, g) in enumerate(chunk):
                    s = p + g
                    inp[b, : len(s)] = torch.tensor(s, dtype=torch.long, device="cuda")
                    attn[b, : len(s)] = 1
                hs = model.model(input_ids=inp, attention_mask=attn).last_hidden_state
                for b, (p, g) in enumerate(chunk):
                    p_len, g_len = len(p), len(g)
                    h_sl = hs[b, p_len - 1 : p_len - 1 + g_len, :]
                    tgt = torch.tensor(g, device="cuda")
                    parts = []
                    for c0 in range(0, g_len, 256):
                        c1 = min(g_len, c0 + 256)
                        lp = torch.log_softmax(model.lm_head(h_sl[c0:c1]).float(), dim=-1)
                        parts.append(lp.gather(-1, tgt[c0:c1].unsqueeze(-1)).squeeze(-1))
                    out_lps.append(torch.cat(parts, dim=0).cpu())
        return out_lps

    def _move_opt_state(opt: torch.optim.Optimizer, device: str):
        for st in opt.state.values():
            for k, v in st.items():
                if isinstance(v, torch.Tensor):
                    st[k] = v.to(device, non_blocking=(device == "cuda"))

    work_ckpt = "/tmp/zerorlm_oolong_v3_ckpt"
    if os.path.exists(work_ckpt):
        shutil.rmtree(work_ckpt)
    saved_opt_state_cpu: Optional[Dict[str, Any]] = None
    cur_ckpt = init_ckpt
    global_step = 0
    est_total_steps = max(1, rounds * (prompts_per_round // groups_per_step))
    round_logs: List[Dict[str, Any]] = []

    def _lr_for_step(step: int) -> float:
        warmup = max(3, int(0.06 * est_total_steps))
        if step < warmup:
            return lr * (step + 1) / warmup
        prog = min(1.0, (step - warmup) / max(1, est_total_steps - warmup))
        return lr * (0.08 + 0.92 * 0.5 * (1.0 + math.cos(math.pi * prog)))

    for r_idx in range(1, rounds + 1):
        tr0 = time.perf_counter()
        # Time guard: stop cleanly if approaching 52 min so post-RL eval ALWAYS finishes inside $4.29!
        if (tr0 - t0_all) > 2900:
            print(f"[budget guard] stopping before round {r_idx} at {tr0-t0_all:.1f}s to preserve eval budget")
            break
        start_i = ((r_idx - 1) * prompts_per_round) % len(train_pool)
        r_tasks = [train_pool[(start_i + k) % len(train_pool)] for k in range(prompts_per_round)]

        llm = _make_llm(cur_ckpt)
        prompts = [_render_rlm_prompt(tok, r) for r in r_tasks]
        sp = SamplingParams(
            temperature=0.7,
            top_p=0.95,
            top_k=50,
            repetition_penalty=1.08,
            max_tokens=max_tokens_train,
            n=group_size,
            logprobs=1,
            seed=seed * 100 + r_idx,
        )
        t_roll = time.perf_counter()
        outs = llm.generate(prompts, sp)
        rollout_s = round(time.perf_counter() - t_roll, 2)

        active_groups: List[List[Dict[str, Any]]] = []
        zero_var_groups = tot_comp = tot_toks = ok_exact = trunc_n = syn_n = hack_n = rt_n = 0
        all_scores: List[float] = []
        for r, o in zip(r_tasks, outs):
            p_ids = list(o.prompt_token_ids)
            grp: List[Dict[str, Any]] = []
            for comp in o.outputs:
                tot_comp += 1
                g_ids = list(comp.token_ids)
                tot_toks += len(g_ids)
                trunc = comp.finish_reason == "length"
                trunc_n += int(trunc)
                code = extract_python_code(comp.text)
                if not code:
                    rew, exact = 0.0, False
                else:
                    ex = exec_repl_safe(r["context_window_text_with_labels"], code, timeout_s=3)
                    st = ex["status"]
                    if st == "syntax_error":
                        syn_n += 1
                    elif st == "policy_hack":
                        hack_n += 1
                    elif st == "runtime_error":
                        rt_n += 1
                    if ex["ready"] and not trunc:
                        sc, exact = score_oolong_answer(ex["content"], r["answer"], r["answer_type"])
                        len_pen = 0.12 * max(0.0, (len(g_ids) - 1800.0) / max(1.0, float(max_tokens_train) - 1800.0))
                        fmt_bonus = 0.05 if not exact else 0.0
                        rew = max(0.0, sc + fmt_bonus - len_pen)
                    elif ex["ready"] and trunc:
                        sc, exact = score_oolong_answer(ex["content"], r["answer"], r["answer_type"])
                        rew = 0.05 * sc
                    else:
                        rew, exact = 0.0, False
                ok_exact += int(exact)
                all_scores.append(rew)
                g_lps = [float(d[tid].logprob) for tid, d in zip(g_ids, comp.logprobs)]
                grp.append({"prompt_ids": p_ids, "gen_ids": g_ids, "rollout_lps": g_lps, "reward": rew})
            rews = [g["reward"] for g in grp]
            mu = sum(rews) / len(rews)
            var = sum((x - mu) ** 2 for x in rews) / len(rews)
            if var < 1e-6 or any(len(g["gen_ids"]) < 2 for g in grp):
                zero_var_groups += 1
                continue
            for g in grp:
                g["adv"] = g["reward"] - mu
            active_groups.append(grp)

        del llm
        gc.collect()
        torch.cuda.empty_cache()

        stat: Dict[str, Any] = {
            "round": r_idx,
            "n_prompts": len(r_tasks),
            "total_completions": tot_comp,
            "rollout_s": rollout_s,
            "agg_rollout_tok_s": round(tot_toks / max(1e-3, rollout_s), 1),
            "mean_reward": round(sum(all_scores) / max(1, len(all_scores)), 4),
            "exact_pass_rate": round(ok_exact / max(1, tot_comp), 4),
            "active_groups": len(active_groups),
            "zero_var_groups": zero_var_groups,
            "effective_batch_frac": round(len(active_groups) / max(1, len(r_tasks)), 4),
            "truncation_rate": round(trunc_n / max(1, tot_comp), 4),
            "syntax_err_rate": round(syn_n / max(1, tot_comp), 4),
            "runtime_err_rate": round(rt_n / max(1, tot_comp), 4),
            "policy_hack_rate": round(hack_n / max(1, tot_comp), 4),
        }
        if not active_groups:
            stat["skipped_zero_variance"] = True
            round_logs.append(stat)
            continue

        flat_seqs = [(g["prompt_ids"], g["gen_ids"]) for grp in active_groups for g in grp]
        ref_model = AutoModelForCausalLM.from_pretrained(MODEL_ID, dtype=torch.bfloat16, device_map="cuda")
        ref_lps_all = _compute_token_lps(ref_model, flat_seqs, mb=micro_batch_size)
        del ref_model
        gc.collect()
        torch.cuda.empty_cache()
        ptr = 0
        for grp in active_groups:
            for g in grp:
                g["ref_lps"] = ref_lps_all[ptr]
                ptr += 1

        model = AutoModelForCausalLM.from_pretrained(cur_ckpt, dtype=torch.bfloat16, device_map="cuda")
        model.gradient_checkpointing_enable()
        model.config.use_cache = False
        model.train()
        opt = torch.optim.AdamW(model.parameters(), lr=lr, betas=(0.9, 0.95), weight_decay=0.01)
        if saved_opt_state_cpu is not None:
            opt.load_state_dict(saved_opt_state_cpu)
            _move_opt_state(opt, "cuda")
            saved_opt_state_cpu = None

        random.Random(seed * 31 + r_idx).shuffle(active_groups)
        kls_old, kls_ref, ratios, losses, gnorms = [], [], [], [], []
        steps_in_round = 0
        norm_tok_len = float(max_tokens_train)

        for gi in range(0, len(active_groups), groups_per_step):
            step_groups = active_groups[gi : gi + groups_per_step]
            step_samples = [g for grp in step_groups for g in grp]
            step_samples.sort(key=lambda s: len(s["prompt_ids"]) + len(s["gen_ids"]))
            cur_lr = _lr_for_step(global_step)
            for pg in opt.param_groups:
                pg["lr"] = cur_lr
            opt.zero_grad()

            denom = float(len(step_samples)) * norm_tok_len
            step_loss_val = 0.0
            for bi in range(0, len(step_samples), micro_batch_size):
                mb_s = step_samples[bi : bi + micro_batch_size]
                max_l = max(len(s["prompt_ids"]) + len(s["gen_ids"]) for s in mb_s)
                inp = torch.full((len(mb_s), max_l), pad_id, dtype=torch.long, device="cuda")
                attn = torch.zeros((len(mb_s), max_l), dtype=torch.long, device="cuda")
                for idx_b, s in enumerate(mb_s):
                    seq = s["prompt_ids"] + s["gen_ids"]
                    inp[idx_b, : len(seq)] = torch.tensor(seq, dtype=torch.long, device="cuda")
                    attn[idx_b, : len(seq)] = 1
                hs_all = model.model(input_ids=inp, attention_mask=attn).last_hidden_state
                mb_loss = torch.zeros((), device="cuda", dtype=torch.float32)
                for idx_b, s in enumerate(mb_s):
                    p_len, g_len = len(s["prompt_ids"]), len(s["gen_ids"])
                    h_sl = hs_all[idx_b, p_len - 1 : p_len - 1 + g_len, :]
                    tgt = torch.tensor(s["gen_ids"], device="cuda")
                    lp_old = torch.tensor(s["rollout_lps"], device="cuda", dtype=torch.float32)
                    lp_ref = s["ref_lps"].to("cuda", dtype=torch.float32)
                    lp_chunks = []
                    for c0 in range(0, g_len, 256):
                        c1 = min(g_len, c0 + 256)
                        lp_c = torch.log_softmax(model.lm_head(h_sl[c0:c1]).float(), dim=-1)
                        lp_chunks.append(lp_c.gather(-1, tgt[c0:c1].unsqueeze(-1)).squeeze(-1))
                    lp_t = torch.cat(lp_chunks, dim=0)

                    log_r = (lp_t - lp_old).clamp(-10.0, 10.0)
                    ratio = torch.exp(log_r)
                    adv = float(s["adv"])
                    tau = 1.0 if adv > 0.0 else 1.05
                    soft_gate = torch.sigmoid(tau * (ratio - 1.0)) * (4.0 / tau)
                    pg_sum = -(soft_gate * adv).sum()

                    log_ref_r = (lp_ref - lp_t).clamp(-10.0, 10.0)
                    kl_ref_tok = (torch.exp(log_ref_r) - log_ref_r - 1.0).clamp(min=0.0)
                    kl_sum = beta_kl * kl_ref_tok.sum()

                    mb_loss = mb_loss + (pg_sum + kl_sum) / denom
                    with torch.no_grad():
                        kls_old.append(float(((ratio - 1.0) - log_r).clamp(min=0.0).mean().item()))
                        kls_ref.append(float(kl_ref_tok.mean().item()))
                        ratios.extend(ratio.detach().cpu().tolist())
                mb_loss.backward()
                step_loss_val += float(mb_loss.item())

            gn = float(torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0).item())
            opt.step()
            global_step += 1
            steps_in_round += 1
            losses.append(step_loss_val)
            gnorms.append(gn)

        if os.path.exists(work_ckpt):
            shutil.rmtree(work_ckpt)
        model.save_pretrained(work_ckpt)
        tok.save_pretrained(work_ckpt)
        cur_ckpt = work_ckpt

        _move_opt_state(opt, "cpu")
        saved_opt_state_cpu = opt.state_dict()
        del model, opt
        gc.collect()
        torch.cuda.empty_cache()

        ratios.sort()
        stat.update({
            "optimizer_steps_in_round": steps_in_round,
            "global_step": global_step,
            "lr_end": round(_lr_for_step(max(0, global_step - 1)), 8),
            "mean_loss": round(sum(losses) / max(1, len(losses)), 6),
            "mean_grad_norm": round(sum(gnorms) / max(1, len(gnorms)), 4),
            "mean_kl_old_k3": round(sum(kls_old) / max(1, len(kls_old)), 6),
            "mean_kl_ref_k3": round(sum(kls_ref) / max(1, len(kls_ref)), 6),
            "is_ratio_p99": round(ratios[min(len(ratios) - 1, int(0.99 * len(ratios)))], 4) if ratios else 1.0,
            "total_round_s": round(time.perf_counter() - tr0, 2),
        })
        print(f"[v3 round {r_idx}]", json.dumps(stat))
        round_logs.append(stat)

    # Save v3 checkpoint BEFORE final eval so nothing can ever be lost!
    if cur_ckpt == work_ckpt:
        if os.path.exists(STAGE2_VOL_PATH):
            shutil.rmtree(STAGE2_VOL_PATH)
        shutil.copytree(work_ckpt, STAGE2_VOL_PATH)
        artifacts_vol.commit()

    # Final official evals on exact v2 144 + full cross-domain n=300 (Turn-1 & Turn-2!) + ALL 378 MBPP+
    llm_post = _make_llm(cur_ckpt)
    v3_144_t1, v3_144_t2 = _eval_oolong_2turn(llm_post, eval_144, "v3_oolong144")
    v3_300_t1, v3_300_t2 = _eval_oolong_2turn(llm_post, eval_300, "v3_oolong300")
    v3_mbpp = _eval_mbpp(llm_post, "v3_mbppplus_all378")
    print("[v3_144 t1]", json.dumps({k: v for k, v in v3_144_t1.items() if k != "sample_failures"}))
    print("[v3_144 t2]", json.dumps({k: v for k, v in v3_144_t2.items() if k != "sample_failures"}))
    print("[v3_300 t1]", json.dumps({k: v for k, v in v3_300_t1.items() if k != "sample_failures"}))
    print("[v3_300 t2]", json.dumps({k: v for k, v in v3_300_t2.items() if k != "sample_failures"}))
    print("[v3 mbpp+]", json.dumps(v3_mbpp))
    del llm_post
    gc.collect()
    torch.cuda.empty_cache()

    tot_s = round(time.perf_counter() - t0_all, 2)
    return {
        "mode": "train_v3",
        "model_id": MODEL_ID,
        "init_ckpt": init_ckpt,
        "gpu": "H100",
        "month_year_samples": my_samples,
        "config": {
            "rounds_completed": len(round_logs),
            "prompts_per_round": prompts_per_round,
            "group_size": group_size,
            "groups_per_step": groups_per_step,
            "lr": lr,
            "beta_kl": beta_kl,
            "max_tokens_train": max_tokens_train,
            "max_tokens_eval": max_tokens_eval,
            "max_ctx_len_train": max_ctx_len_train,
            "weighted_train_pool_size": len(train_pool),
            "total_optimizer_steps_v3": global_step,
            "enforce_eager": True,
            "enable_prefix_caching": False,
        },
        "base_oolong300_turn1": base300_t1,
        "base_oolong300_turn2": base300_t2,
        "v3_oolong144_turn1": v3_144_t1,
        "v3_oolong144_turn2": v3_144_t2,
        "v3_oolong300_turn1": v3_300_t1,
        "v3_oolong300_turn2": v3_300_t2,
        "delta_300_t1_official_pts": round((v3_300_t1["official_mean_score"] - base300_t1["official_mean_score"]) * 100.0, 2),
        "delta_300_t1_exact_pts": round((v3_300_t1["exact_pass_rate"] - base300_t1["exact_pass_rate"]) * 100.0, 2),
        "delta_300_t2_official_pts": round((v3_300_t2["official_mean_score"] - base300_t2["official_mean_score"]) * 100.0, 2),
        "delta_300_t2_exact_pts": round((v3_300_t2["exact_pass_rate"] - base300_t2["exact_pass_rate"]) * 100.0, 2),
        "delta_300_t2_vs_base_t1_official_pts": round((v3_300_t2["official_mean_score"] - base300_t1["official_mean_score"]) * 100.0, 2),
        "base_mbppplus": base_mbpp,
        "v3_mbppplus": v3_mbpp,
        "delta_mbppplus_pts": round((v3_mbpp["pass_at_1"] - base_mbpp["pass_at_1"]) * 100.0, 2),
        "train_rounds": round_logs,
        "saved_volume_path": f"zerorlm-artifacts:{STAGE2_VOL_PATH}" if cur_ckpt == work_ckpt else None,
        "total_elapsed_s": tot_s,
        "est_gpu_cost_usd": round(tot_s * H100_PER_SEC, 4),
    }


@app.local_entrypoint()
def main(
    out: str = "results/oolong_v3_train.json",
    rounds: int = 6,
    prompts_per_round: int = 72,
    lr: float = 2.5e-6,
    beta_kl: float = 0.015,
):
    res = run_oolong_v3.remote(
        rounds=rounds,
        prompts_per_round=prompts_per_round,
        lr=lr,
        beta_kl=beta_kl,
    )
    txt = json.dumps(res, indent=2)
    print(txt)
    os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
    with open(out, "w", encoding="utf-8") as f:
        f.write(txt + "\n")
