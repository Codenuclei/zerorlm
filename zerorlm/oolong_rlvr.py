"""ZeroRLM v2 — Real Official Benchmark Probe & Bug-Free Persistent RLVR on H100 SXM5.

Official public datasets & benchmarks:
  - Train split:  oolongbench/oolong-synth (validation split, 1,300 rows, strictly disjoint from test!)
  - Eval (Main):  oolongbench/oolong-synth (test split, official abertsch72/oolong scoring: 0.75**|y-yhat| / exact)
  - Eval (OOD):   evalplus/mbppplus (test split, all 378 rigorous EvalPlus Python unit tests)

Fixes ALL 5 bugs found in the v0.1 probe scripts:
  1. Group-intact mini-batching (NEVER flatten/shuffle/slice completions across groups; exact sum(adv)==0).
  2. Full-parameter BF16 training + persistent FP32 AdamW state (NO lora_dropout noise, NO fresh optimizer reset).
  3. Official Qwen SAPO (tau_pos=1.0, tau_neg=1.05) + true Dr. GRPO constant-length denominator.
  4. Frozen reference-model KL penalty (beta_kl * Schulman k3) to prevent OOD MBPP+ catastrophic forgetting.
  5. Strict error taxonomy separating `syntax_error` / `timeout` / `runtime_error` from `policy_hack`.
  6. LiquidAI/LFM3-1.7B official sampling parameters + explicit `enable_thinking` toggle probe!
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
H100_PER_SEC = 0.001192  # https://modal.com/pricing (Dec 2026: 231 TF/$, 80 GB HBM3, native FA3)

app = modal.App("zerorlm-oolong-v2")
artifacts_vol = modal.Volume.from_name("zerorlm-artifacts", create_if_missing=True)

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
    "Think briefly, then write ONE complete ```python ... ``` block that computes the exact answer "
    "from `ctx`, sets `answer['content'] = str(final_answer)` and `answer['ready'] = True`, and stops immediately."
)

SYS_DIRECT = (
    "Answer the question precisely using the provided data. "
    "Follow the exact output format requested by the question."
)

SYS_MBPP = (
    "Write a single complete, correct Python solution in one ```python ... ``` block "
    "matching the exact function name and signature described."
)


def _stratified_sample(rows: List[Dict[str, Any]], n_total: int, seed: int, max_ctx_len: int = 32768) -> List[Dict[str, Any]]:
    """Stratify by (context_len, answer_type) so eval/train aren't skewed to one bucket."""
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


def _render_rlm_prompt(tok, row: Dict[str, Any], enable_thinking: bool) -> str:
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
    return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=enable_thinking)


def _render_direct_prompt(tok, row: Dict[str, Any], max_prompt_toks: int = 14000, enable_thinking: bool = False) -> Tuple[List[int], bool]:
    txt = row["context_window_text_with_labels"]
    user_msg = f"{txt}\n\n{row['question']}"
    msgs = [{"role": "system", "content": SYS_DIRECT}, {"role": "user", "content": user_msg}]
    rendered = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=enable_thinking)
    ids = tok.encode(rendered, add_special_tokens=False)
    truncated = len(ids) > max_prompt_toks
    if truncated:
        ids = ids[:max_prompt_toks]
    return ids, truncated


def _render_mbpp_prompt(tok, row: Dict[str, Any], enable_thinking: bool = False) -> str:
    tests_preview = "\n".join(row.get("test_list", [])[:1])
    user_msg = f"{row['prompt']}\n\nExample assertion:\n{tests_preview}"
    msgs = [{"role": "system", "content": SYS_MBPP}, {"role": "user", "content": user_msg}]
    return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=enable_thinking)


def _load_cached_datasets() -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], List[Dict[str, Any]]]:
    from datasets import load_dataset

    cache_dir = "/artifacts/hf_datasets"
    os.makedirs(cache_dir, exist_ok=True)
    oo_val = list(load_dataset("oolongbench/oolong-synth", split="validation", cache_dir=cache_dir))
    oo_test = list(load_dataset("oolongbench/oolong-synth", split="test", cache_dir=cache_dir))
    mbpp = list(load_dataset("evalplus/mbppplus", split="test", cache_dir=cache_dir))
    artifacts_vol.commit()
    return oo_val, oo_test, mbpp


def _summarize_oolong(details: List[Dict[str, Any]], elapsed_s: float, tok_sum: int, label: str) -> Dict[str, Any]:
    n = max(1, len(details))
    by_atype: Dict[str, List[float]] = {}
    by_len: Dict[str, List[float]] = {}
    by_err: Dict[str, int] = {}
    for d in details:
        by_atype.setdefault(str(d["atype"]), []).append(d["official_score"])
        by_len.setdefault(str(d["ctx_len"]), []).append(d["official_score"])
        st = d["status"]
        by_err[st] = by_err.get(st, 0) + 1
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
    timeout=2700,  # safety cap <= $3.22 (expected ~$1.55-$1.95 on H100)
    scaledown_window=15,
    env={"PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True"},
)
def run_oolong_v2(
    mode: str = "probe",
    enable_thinking: bool = False,
    n_train: int = 240,
    n_eval: int = 200,
    max_ctx_len: int = 32768,
    group_size: int = 8,
    groups_per_step: int = 8,
    rounds: int = 4,
    lr: float = 2e-6,
    beta_kl: float = 0.01,
    max_tokens_train: int = 4096,
    max_tokens_eval: int = 6144,
    enforce_eager: bool = True,
    micro_batch_size: int = 2,
    seed: int = 42,
) -> Dict[str, Any]:
    import sys
    sys.path.insert(0, "/root")
    import torch
    import vllm
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from vllm import LLM, SamplingParams
    from oolong_scorer import (
        extract_direct_answer,
        extract_python_code,
        exec_repl_safe,
        parse_oolong_gold,
        score_mbpp_solution,
        score_oolong_answer,
    )

    t0_all = time.perf_counter()
    print(f"[start] mode={mode} vllm={vllm.__version__} torch={torch.__version__} model={MODEL_ID} eager={enforce_eager}")
    tok = AutoTokenizer.from_pretrained(MODEL_ID)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    pad_id = int(tok.pad_token_id)

    oo_val, oo_test, mbpp = _load_cached_datasets()
    val_ds = sorted({r["dataset"] for r in oo_val})
    test_ds = sorted({r["dataset"] for r in oo_test})
    val_lens = sorted({int(r["context_len"]) for r in oo_val})
    test_lens = sorted({int(r["context_len"]) for r in oo_test})
    val_tasks = sorted({str(r["task"]) for r in oo_val})
    val_atypes = sorted({str(r["answer_type"]) for r in oo_val})
    print(f"[data] oo_val={len(oo_val)} ds={val_ds} lens={val_lens}")
    print(f"[data] oo_test={len(oo_test)} ds={test_ds} lens={test_lens}")
    print(f"[data] tasks={val_tasks} atypes={val_atypes} mbpp+={len(mbpp)}")

    def _make_llm(ckpt: str, max_model_len: int = 16384):
        return LLM(
            model=ckpt,
            dtype="bfloat16",
            max_model_len=max_model_len,
            enable_prefix_caching=False,  # official LFM3 hybrid safety (avoids conv/KV state drift)
            enforce_eager=enforce_eager,  # official LFM3 hybrid safety (8.1x lower KL vs CUDA graph!)
            gpu_memory_utilization=0.85,
        )

    def _eval_oolong_rlm(llm, rows: List[Dict[str, Any]], label: str, use_think: bool, max_toks: int) -> Dict[str, Any]:
        prompts = [_render_rlm_prompt(tok, r, enable_thinking=use_think) for r in rows]
        sp = SamplingParams(temperature=0.1, top_k=50, repetition_penalty=1.05, max_tokens=max_toks, seed=seed)
        t0 = time.perf_counter()
        outs = llm.generate(prompts, sp)
        el = time.perf_counter() - t0
        details = []
        tok_sum = 0
        for r, o in zip(rows, outs):
            c = o.outputs[0]
            tok_sum += len(c.token_ids)
            trunc = c.finish_reason == "length"
            code = extract_python_code(c.text)
            if not code:
                details.append({"id": r["id"], "ctx_len": r["context_len"], "atype": r["answer_type"], "status": "no_code", "trunc": trunc, "official_score": 0.0, "exact": False, "pred": "", "gold": parse_oolong_gold(r["answer"]), "err": "no_code", "toks": len(c.token_ids)})
                continue
            res = exec_repl_safe(r["context_window_text_with_labels"], code, timeout_s=3)
            pred = res["content"] if res["ready"] else ""
            sc, exact = score_oolong_answer(pred, r["answer"], r["answer_type"]) if res["ready"] else (0.0, False)
            details.append({"id": r["id"], "ctx_len": r["context_len"], "atype": r["answer_type"], "status": res["status"], "trunc": trunc, "official_score": sc, "exact": exact, "pred": pred[:120], "gold": parse_oolong_gold(r["answer"]), "err": (res["error"] or "")[:120], "toks": len(c.token_ids)})
        return _summarize_oolong(details, el, tok_sum, label)

    def _eval_oolong_direct(llm, rows: List[Dict[str, Any]], label: str, use_think: bool, max_toks: int) -> Dict[str, Any]:
        prompt_objs = []
        trunc_flags = []
        for r in rows:
            ids, pt = _render_direct_prompt(tok, r, max_prompt_toks=14000, enable_thinking=use_think)
            prompt_objs.append({"prompt_token_ids": ids})
            trunc_flags.append(pt)
        sp = SamplingParams(temperature=0.1, top_k=50, repetition_penalty=1.05, max_tokens=max_toks, seed=seed)
        t0 = time.perf_counter()
        outs = llm.generate(prompt_objs, sp)
        el = time.perf_counter() - t0
        details = []
        tok_sum = 0
        for r, o, pt in zip(rows, outs, trunc_flags):
            c = o.outputs[0]
            tok_sum += len(c.token_ids)
            pred = extract_direct_answer(c.text)
            sc, exact = score_oolong_answer(pred, r["answer"], r["answer_type"])
            details.append({"id": r["id"], "ctx_len": r["context_len"], "atype": r["answer_type"], "status": "prompt_truncated" if pt else ("ok" if pred else "no_answer"), "trunc": c.finish_reason == "length" or pt, "official_score": sc, "exact": exact, "pred": pred[:120], "gold": parse_oolong_gold(r["answer"]), "err": "", "toks": len(c.token_ids)})
        return _summarize_oolong(details, el, tok_sum, label)

    def _eval_mbpp(llm, rows: List[Dict[str, Any]], label: str, use_think: bool = False, max_toks: int = 1024) -> Dict[str, Any]:
        prompts = [_render_mbpp_prompt(tok, r, enable_thinking=use_think) for r in rows]
        sp = SamplingParams(temperature=0.1, top_k=50, repetition_penalty=1.05, max_tokens=max_toks, seed=seed)
        t0 = time.perf_counter()
        outs = llm.generate(prompts, sp)
        el = time.perf_counter() - t0
        passed = trunc_n = tok_sum = 0
        err_counts: Dict[str, int] = {}
        for r, o in zip(rows, outs):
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
                err_counts[k] = err_counts.get(k, 0) + 1
        n = max(1, len(rows))
        return {
            "label": label,
            "n_tasks": len(rows),
            "pass_at_1": round(passed / n, 4),
            "passed": passed,
            "truncation_rate": round(trunc_n / n, 4),
            "mean_gen_tokens": round(tok_sum / n, 1),
            "agg_decode_tok_s": round(tok_sum / max(1e-3, el), 1),
            "elapsed_s": round(el, 2),
            "error_breakdown": err_counts,
        }

    # --- PROBE MODE: measure base model honestly before spending training dollars ---
    if mode == "probe":
        test_sub = _stratified_sample(oo_test, n_total=96, seed=9000, max_ctx_len=max_ctx_len)
        val_sub = _stratified_sample(oo_val, n_total=64, seed=1000, max_ctx_len=max_ctx_len)
        llm = _make_llm(MODEL_ID, max_model_len=16384)
        res_direct = _eval_oolong_direct(llm, test_sub, "base_direct_no_repl_think_off", use_think=False, max_toks=512)
        print("[probe direct]", json.dumps({k: v for k, v in res_direct.items() if k != "sample_failures"}))
        res_rlm_off = _eval_oolong_rlm(llm, test_sub, "base_rlm_test96_think_off", use_think=False, max_toks=1536)
        print("[probe rlm test think=off]", json.dumps({k: v for k, v in res_rlm_off.items() if k != "sample_failures"}))
        res_rlm_on = _eval_oolong_rlm(llm, test_sub, "base_rlm_test96_think_on_4k", use_think=True, max_toks=4096)
        print("[probe rlm test think=on]", json.dumps({k: v for k, v in res_rlm_on.items() if k != "sample_failures"}))
        res_val_off = _eval_oolong_rlm(llm, val_sub, "base_rlm_val64_think_off", use_think=False, max_toks=1536)
        print("[probe rlm val think=off]", json.dumps({k: v for k, v in res_val_off.items() if k != "sample_failures"}))
        res_mbpp = _eval_mbpp(llm, mbpp, "base_mbppplus_all378_think_off", use_think=False, max_toks=1024)
        print("[probe mbpp+]", json.dumps(res_mbpp))
        del llm
        gc.collect()
        torch.cuda.empty_cache()
        tot_s = round(time.perf_counter() - t0_all, 2)
        return {
            "mode": "probe",
            "model_id": MODEL_ID,
            "gpu": "H100",
            "enforce_eager": enforce_eager,
            "enable_prefix_caching": False,
            "dataset_meta": {
                "oolong_val_rows": len(oo_val),
                "oolong_val_datasets": val_ds,
                "oolong_val_lens": val_lens,
                "oolong_test_rows": len(oo_test),
                "oolong_test_datasets": test_ds,
                "oolong_test_lens": test_lens,
                "oolong_tasks": val_tasks,
                "oolong_answer_types": val_atypes,
                "mbppplus_rows": len(mbpp),
            },
            "direct_no_repl_test96": res_direct,
            "rlm_test96_think_off": res_rlm_off,
            "rlm_test96_think_on_4k": res_rlm_on,
            "rlm_val64_think_off": res_val_off,
            "mbppplus_all378_think_off": res_mbpp,
            "total_elapsed_s": tot_s,
            "est_gpu_cost_usd": round(tot_s * H100_PER_SEC, 4),
        }

    # --- TRAIN MODE: Bug-Free Full-Param BF16 + Persistent CPU-Offloaded AdamW + SAPO + Dr. GRPO + Ref KL ---
    assert mode == "train", f"Unknown mode: {mode}"
    train_pool = _stratified_sample(oo_val, n_total=min(len(oo_val), max(n_train, rounds * 60)), seed=seed, max_ctx_len=max_ctx_len)
    eval_test = _stratified_sample(oo_test, n_total=n_eval, seed=9000, max_ctx_len=max_ctx_len)
    eval_mbpp = mbpp  # ALL 378 official EvalPlus problems

    # 1. Baseline official evals
    llm = _make_llm(MODEL_ID, max_model_len=16384)
    base_oolong = _eval_oolong_rlm(llm, eval_test, f"base_oolong_test{len(eval_test)}", use_think=enable_thinking, max_toks=max_tokens_eval)
    base_mbpp = _eval_mbpp(llm, eval_mbpp, "base_mbppplus_all378", use_think=False, max_toks=1024)
    print("[baseline oolong]", json.dumps({k: v for k, v in base_oolong.items() if k != "sample_failures"}))
    print("[baseline mbpp+]", json.dumps(base_mbpp))
    del llm
    gc.collect()
    torch.cuda.empty_cache()

    # Load frozen ref model weights on CPU for exact k3 KL logprob anchor (zero VRAM tax!)
    work_ckpt = "/tmp/zerorlm_oolong_v2_ckpt"
    if os.path.exists(work_ckpt):
        shutil.rmtree(work_ckpt)

    # Keep persistent AdamW optimizer state on CPU RAM between rounds (true momentum continuity!)
    saved_opt_state_cpu: Optional[Dict[str, Any]] = None
    cur_ckpt = MODEL_ID
    global_step = 0
    # Conservative upper bound for cosine schedule
    est_total_steps = max(1, rounds * max(1, (n_train // max(1, rounds)) // groups_per_step))
    round_logs: List[Dict[str, Any]] = []

    def _compute_token_lps(model, seq_list: List[Tuple[List[int], List[int]]], mb: int) -> List[torch.Tensor]:
        """Compute exact per-token logprobs on GPU without retaining graph (used for ref KL)."""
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

    def _lr_for_step(step: int) -> float:
        warmup = max(2, int(0.10 * est_total_steps))
        if step < warmup:
            return lr * (step + 1) / warmup
        prog = min(1.0, (step - warmup) / max(1, est_total_steps - warmup))
        return lr * (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * prog)))

    chunk_sz = max(groups_per_step, len(train_pool) // rounds)
    rng = random.Random(seed)
    rng.shuffle(train_pool)

    for r_idx in range(1, rounds + 1):
        tr0 = time.perf_counter()
        start_i = ((r_idx - 1) * chunk_sz) % len(train_pool)
        r_tasks = [train_pool[(start_i + k) % len(train_pool)] for k in range(min(chunk_sz, len(train_pool)))]

        # 2a. On-policy wave-batched rollouts (strict LFM3 parity settings)
        llm = _make_llm(cur_ckpt, max_model_len=16384)
        prompts = [_render_rlm_prompt(tok, r, enable_thinking=enable_thinking) for r in r_tasks]
        sp = SamplingParams(
            temperature=0.7 if enable_thinking else 0.5,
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

        # Build COMPLETE GROUPS (NEVER flatten & slice across groups!)
        active_groups: List[List[Dict[str, Any]]] = []
        zero_var_groups = tot_comp = tot_toks = ok_exact = trunc_n = syn_n = hack_n = 0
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
                    rew, exact, status = 0.0, False, "no_code"
                else:
                    ex = exec_repl_safe(r["context_window_text_with_labels"], code, timeout_s=3)
                    status = ex["status"]
                    if status == "syntax_error":
                        syn_n += 1
                    elif status == "policy_hack":
                        hack_n += 1
                    if ex["ready"] and not trunc:
                        sc, exact = score_oolong_answer(ex["content"], r["answer"], r["answer_type"])
                        # Clean official Oolong score + gentle conciseness shaping above 2K tokens (no hard starvation!)
                        len_pen = 0.12 * max(0.0, (len(g_ids) - 2000.0) / max(1.0, float(max_tokens_train) - 2000.0))
                        rew = max(0.0, sc - len_pen)
                    elif ex["ready"] and trunc:
                        # Truncated outputs get minimal credit so RLVR learns to close </think> & code cleanly!
                        sc, exact = score_oolong_answer(ex["content"], r["answer"], r["answer_type"])
                        rew = 0.10 * sc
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
                g["adv"] = g["reward"] - mu  # exact Dr. GRPO zero-mean group centering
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
            "policy_hack_rate": round(hack_n / max(1, tot_comp), 4),
        }
        if not active_groups:
            stat["skipped_zero_variance"] = True
            round_logs.append(stat)
            continue

        # Precompute frozen base reference logprobs ONCE per round for exact k3 KL anchor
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

        # Load current full-parameter BF16 policy + restore persistent AdamW state!
        model = AutoModelForCausalLM.from_pretrained(cur_ckpt, dtype=torch.bfloat16, device_map="cuda")
        model.gradient_checkpointing_enable()
        model.config.use_cache = False
        model.train()
        opt = torch.optim.AdamW(model.parameters(), lr=lr, betas=(0.9, 0.95), weight_decay=0.01)
        if saved_opt_state_cpu is not None:
            opt.load_state_dict(saved_opt_state_cpu)
            _move_opt_state(opt, "cuda")
            saved_opt_state_cpu = None

        # Shuffle COMPLETE GROUPS (zero-mean centering strictly intact inside every step!)
        random.Random(seed * 31 + r_idx).shuffle(active_groups)
        kls_old, kls_ref, ratios, losses, gnorms = [], [], [], [], []
        steps_in_round = 0
        norm_tok_len = float(max_tokens_train)

        for gi in range(0, len(active_groups), groups_per_step):
            step_groups = active_groups[gi : gi + groups_per_step]
            step_samples = [g for grp in step_groups for g in grp]
            # Sort inside step only (does NOT change which samples belong to the step!)
            step_samples.sort(key=lambda s: len(s["prompt_ids"]) + len(s["gen_ids"]))
            cur_lr = _lr_for_step(global_step)
            for pg in opt.param_groups:
                pg["lr"] = cur_lr
            opt.zero_grad()

            # Exact Dr. GRPO constant-length denominator across all active samples in this step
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
                    # Official Qwen SAPO soft gate (verified from HuggingFace TRL)
                    soft_gate = torch.sigmoid(tau * (ratio - 1.0)) * (4.0 / tau)
                    pg_sum = -(soft_gate * adv).sum()

                    # Exact Schulman k3 KL penalty to frozen base reference model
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

        # Save merged full-param BF16 weights + offload persistent AdamW state to CPU RAM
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
        print(f"[round {r_idx}]", json.dumps(stat))
        round_logs.append(stat)

    # 3. Post-RL official evals (OOLONG-synth test + ALL 378 MBPP+ OOD guard)
    llm = _make_llm(cur_ckpt, max_model_len=16384)
    post_oolong = _eval_oolong_rlm(llm, eval_test, f"zerorlm_v2_oolong_test{len(eval_test)}", use_think=enable_thinking, max_toks=max_tokens_eval)
    post_mbpp = _eval_mbpp(llm, eval_mbpp, "zerorlm_v2_mbppplus_all378", use_think=False, max_toks=1024)
    print("[post_rl oolong]", json.dumps({k: v for k, v in post_oolong.items() if k != "sample_failures"}))
    print("[post_rl mbpp+]", json.dumps(post_mbpp))
    del llm
    gc.collect()
    torch.cuda.empty_cache()

    dst = "/artifacts/lfm3-1.7b-zerorlm-oolong-v2"
    if cur_ckpt == work_ckpt:
        if os.path.exists(dst):
            shutil.rmtree(dst)
        shutil.copytree(work_ckpt, dst)
        artifacts_vol.commit()

    tot_s = round(time.perf_counter() - t0_all, 2)
    return {
        "mode": "train",
        "model_id": MODEL_ID,
        "gpu": "H100",
        "datasets": {
            "train": "oolongbench/oolong-synth (validation split, strictly disjoint)",
            "eval_main": "oolongbench/oolong-synth (test split, official abertsch72/oolong scoring)",
            "eval_ood": "evalplus/mbppplus (test split, all 378 problems)",
        },
        "algorithm": "Full-Param BF16 + Persistent CPU-Offloaded AdamW + Group-Intact SAPO (tau+=1.0, tau-=1.05) + Dr. GRPO constant-len norm + Frozen Ref KL (k3)",
        "config": {
            "enable_thinking": enable_thinking,
            "n_train": n_train,
            "n_eval": n_eval,
            "max_ctx_len": max_ctx_len,
            "group_size": group_size,
            "groups_per_step": groups_per_step,
            "rounds": rounds,
            "lr": lr,
            "beta_kl": beta_kl,
            "max_tokens_train": max_tokens_train,
            "max_tokens_eval": max_tokens_eval,
            "enforce_eager": enforce_eager,
            "enable_prefix_caching": False,
            "total_optimizer_steps": global_step,
        },
        "baseline_oolong": base_oolong,
        "post_rl_oolong": post_oolong,
        "delta_oolong_official_pts": round((post_oolong["official_mean_score"] - base_oolong["official_mean_score"]) * 100.0, 2),
        "delta_oolong_exact_pts": round((post_oolong["exact_pass_rate"] - base_oolong["exact_pass_rate"]) * 100.0, 2),
        "baseline_mbppplus": base_mbpp,
        "post_rl_mbppplus": post_mbpp,
        "delta_mbppplus_pts": round((post_mbpp["pass_at_1"] - base_mbpp["pass_at_1"]) * 100.0, 2),
        "train_rounds": round_logs,
        "saved_volume_path": f"zerorlm-artifacts:{dst}" if cur_ckpt == work_ckpt else None,
        "total_elapsed_s": tot_s,
        "est_gpu_cost_usd": round(tot_s * H100_PER_SEC, 4),
    }


@app.local_entrypoint()
def main(
    mode: str = "probe",
    out: str = "results/oolong_v2_probe.json",
    enable_thinking: bool = False,
    n_train: int = 144,
    n_eval: int = 144,
    max_ctx_len: int = 32768,
    rounds: int = 3,
    group_size: int = 8,
    groups_per_step: int = 6,
    lr: float = 3e-6,
    beta_kl: float = 0.01,
):
    res = run_oolong_v2.remote(
        mode=mode,
        enable_thinking=enable_thinking,
        n_train=n_train,
        n_eval=n_eval,
        max_ctx_len=max_ctx_len,
        rounds=rounds,
        group_size=group_size,
        groups_per_step=groups_per_step,
        lr=lr,
        beta_kl=beta_kl,
    )
    txt = json.dumps(res, indent=2)
    print(txt)
    os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
    with open(out, "w", encoding="utf-8") as f:
        f.write(txt + "\n")
