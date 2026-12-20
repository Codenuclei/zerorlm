"""Hard, non-saturated RLM systems tasks (inference/RL/MoE) with exact oracles & verifiers.

Every task avoids giving away Python code directly in the prompt and avoids empty-zero ambiguity.
Designed so small coding models (e.g., LFM3-1.7B) exhibit rich group reward variance for RLVR:
1. `kv_lru_sim`:      KV-cache LRU block-eviction simulator (64-token alignment, micro-batch waves)
2. `moe_cap_sim`:     MoE top-2 expert capacity-drop & overflow-token simulator
3. `async_rl_filter`: Async RL staleness + DDIS importance-ratio filter & Schulman k3 KL counter
"""

from __future__ import annotations

import math
import random
from typing import Any, Dict, List


def make_kv_lru_task(seed: int) -> Dict[str, Any]:
    """Compute total KV blocks fetched (misses) across 64-tok-aligned blocks under LRU eviction."""
    rng = random.Random(seed)
    block_size = 64
    cap_blocks = rng.choice([8, 10, 12, 16])
    n_prefixes = rng.randint(5, 8)
    # Build deterministic shared-prefix IDs mapped to block counts (multiples of 64 tokens)
    prefixes = {f"p{k}": rng.randint(1, 5) * block_size for k in range(n_prefixes)}
    reqs: List[Dict[str, Any]] = []
    for i in range(90):
        pid = rng.choice(list(prefixes.keys()))
        # Request asks for a subset/full prefix length rounded up to block boundary
        extra = rng.choice([0, 16, 48, 64, 96])
        prompt_toks = prefixes[pid] + extra
        reqs.append({"req_id": i, "prefix_id": pid, "prompt_toks": prompt_toks, "block_size": block_size})

    # Exact LRU oracle (key = (prefix_id, block_idx))
    from collections import OrderedDict

    cache: OrderedDict[Any, bool] = OrderedDict()
    misses = 0
    for r in reqs:
        nb = (r["prompt_toks"] + block_size - 1) // block_size
        # Only shared prefix blocks (first nb-1 if extra>0? Keep spec crystal clear: ALL blocks keyed by (prefix_id, b))
        for b in range(nb):
            k = (r["prefix_id"], b)
            if k in cache:
                cache.move_to_end(k)
            else:
                misses += 1
                cache[k] = True
                if len(cache) > cap_blocks:
                    cache.popitem(last=False)

    prompt = (
        f"`ctx` is a list of {len(reqs)} request dicts with keys `req_id, prefix_id, prompt_toks, block_size` "
        f"(all `block_size == {block_size}`). Simulate a single-level **LRU KV-block cache** with capacity **`{cap_blocks}` blocks**. "
        f"For each request in order, compute `num_blocks = ceil(prompt_toks / {block_size})`, and for each block index `b` in `0..num_blocks-1`, "
        "look up key `(prefix_id, b)`: on hit, mark it most-recently-used; on miss, increment `misses`, insert it as MRU, "
        "and if cache size exceeds capacity evict the least-recently-used key. "
        "Store the integer `str(misses)` in `answer['content']` and set `answer['ready'] = True`."
    )
    oracle = (
        "from collections import OrderedDict\n"
        f"cap = {cap_blocks}\n"
        f"bs = {block_size}\n"
        "cache = OrderedDict()\n"
        "misses = 0\n"
        "for r in ctx:\n"
        "    nb = (r['prompt_toks'] + bs - 1) // bs\n"
        "    for b in range(nb):\n"
        "        k = (r['prefix_id'], b)\n"
        "        if k in cache:\n"
        "            cache.move_to_end(k)\n"
        "        else:\n"
        "            misses += 1\n"
        "            cache[k] = True\n"
        "            if len(cache) > cap:\n"
        "                cache.popitem(last=False)\n"
        "answer['content'] = str(misses)\n"
        "answer['ready'] = True\n"
    )
    return {
        "task_id": f"kv_lru_{seed}",
        "family": "kv_lru_sim",
        "prompt": prompt,
        "ctx": reqs,
        "expected": str(misses),
        "oracle": oracle,
    }


def make_moe_cap_task(seed: int) -> Dict[str, Any]:
    """Compute total dropped top-2 expert assignments per micro-batch under capacity limit."""
    rng = random.Random(seed)
    n_experts = 8
    mb_size = rng.choice([12, 16, 20])
    cap_factor = rng.choice([1.0, 1.25, 1.5])
    n_batches = 12
    events: List[Dict[str, Any]] = []
    # Skewed Zipf-like routing so drops actually occur!
    weights = [1.0 / ((e + 1) ** 1.15) for e in range(n_experts)]
    for b in range(n_batches):
        for t in range(mb_size):
            e1 = rng.choices(range(n_experts), weights=weights, k=1)[0]
            e2 = rng.choices([x for x in range(n_experts) if x != e1], weights=[weights[x] for x in range(n_experts) if x != e1], k=1)[0]
            events.append({"batch": b, "tok": t, "experts": [e1, e2]})

    # Exact oracle: capacity = floor(cap_factor * (2 * mb_size / n_experts)), minimum 1
    cap = max(1, int(math.floor(cap_factor * (2 * mb_size / n_experts))))
    dropped = 0
    for b in range(n_batches):
        counts = [0] * n_experts
        for ev in events:
            if ev["batch"] != b:
                continue
            for e in ev["experts"]:
                if counts[e] < cap:
                    counts[e] += 1
                else:
                    dropped += 1

    prompt = (
        f"`ctx` is a list of {len(events)} MoE top-2 routing events with keys `batch, tok, experts` "
        f"(where `experts` is a 2-element list of expert IDs in `0..{n_experts-1}`). "
        f"Within each `batch` independently (micro-batch size `{mb_size}`, `{n_experts}` experts, `cap_factor={cap_factor}`), "
        f"each expert has token-slot capacity `cap = max(1, floor(cap_factor * (2 * {mb_size} / {n_experts})))`. "
        "Iterate events in list order; for each `e` in `ev['experts']`, accept it if that expert's load in the current batch `< cap`, "
        "otherwise increment `dropped`. Store `str(dropped)` in `answer['content']` and set `answer['ready'] = True`."
    )
    oracle = (
        "import math\n"
        f"cap = max(1, int(math.floor({cap_factor} * (2 * {mb_size} / {n_experts}))))\n"
        "dropped = 0\n"
        "batches = {}\n"
        "for ev in ctx:\n"
        "    b = ev['batch']\n"
        "    if b not in batches: batches[b] = {}\n"
        "    for e in ev['experts']:\n"
        "        c = batches[b].get(e, 0)\n"
        "        if c < cap: batches[b][e] = c + 1\n"
        "        else: dropped += 1\n"
        "answer['content'] = str(dropped)\n"
        "answer['ready'] = True\n"
    )
    return {
        "task_id": f"moe_cap_{seed}",
        "family": "moe_cap_sim",
        "prompt": prompt,
        "ctx": events,
        "expected": str(dropped),
        "oracle": oracle,
    }


def make_async_rl_filter_task(seed: int) -> Dict[str, Any]:
    """Count kept tokens and sum rounded Schulman k3 KL*1000 under staleness + DDIS bounds."""
    rng = random.Random(seed)
    max_s = rng.choice([3, 4, 5])
    lo = rng.choice([0.75, 0.80, 0.85])
    hi = rng.choice([1.20, 1.25, 1.30])
    rows: List[Dict[str, Any]] = []
    kept = 0
    k3_sum = 0.0
    for i in range(180):
        vt = 12
        vr = vt - rng.randint(0, 8)
        lp_r = round(rng.uniform(-4.5, -0.1), 4)
        drift = rng.gauss(0.0, 0.22)
        lp_t = round(lp_r + drift, 4)
        rows.append({"id": i, "v_roll": vr, "v_train": vt, "logp_r": lp_r, "logp_t": lp_t})
        s = vt - vr
        r = math.exp(lp_t - lp_r)
        if s <= max_s and lo < r < hi:
            kept += 1
            k3_sum += max(0.0, (r - 1.0) - (lp_t - lp_r))
    # Combine into unambiguous single integer: kept * 10000 + round(k3_sum * 1000)
    ans_int = kept * 10000 + round(k3_sum * 1000)
    prompt = (
        f"`ctx` is a list of {len(rows)} async RL token logs with keys `id, v_roll, v_train, logp_r, logp_t`. "
        f"Filter tokens where staleness `(v_train - v_roll) <= {max_s}` AND importance ratio `r = exp(logp_t - logp_r)` "
        f"satisfies `{lo} < r < {hi}` (strict inequalities). "
        "For kept tokens, let `kept` be their count and `k3_sum` be the sum of `max(0.0, (r - 1.0) - (logp_t - logp_r))`. "
        "Compute the integer `kept * 10000 + round(k3_sum * 1000)`, store `str(...)` in `answer['content']`, and set `answer['ready'] = True`."
    )
    oracle = (
        "import math\n"
        f"max_s, lo, hi = {max_s}, {lo}, {hi}\n"
        "kept, k3_sum = 0, 0.0\n"
        "for row in ctx:\n"
        "    lr = row['logp_t'] - row['logp_r']\n"
        "    r = math.exp(lr)\n"
        "    if (row['v_train'] - row['v_roll']) <= max_s and lo < r < hi:\n"
        "        kept += 1\n"
        "        k3_sum += max(0.0, (r - 1.0) - lr)\n"
        "answer['content'] = str(kept * 10000 + round(k3_sum * 1000))\n"
        "answer['ready'] = True\n"
    )
    return {
        "task_id": f"async_rl_{seed}",
        "family": "async_rl_filter",
        "prompt": prompt,
        "ctx": rows,
        "expected": str(ans_int),
        "oracle": oracle,
    }


def build_hard_suite(n_per_family: int, base_seed: int) -> List[Dict[str, Any]]:
    tasks: List[Dict[str, Any]] = []
    for i in range(n_per_family):
        tasks.append(make_kv_lru_task(base_seed + i))
        tasks.append(make_moe_cap_task(base_seed + 1000 + i))
        tasks.append(make_async_rl_filter_task(base_seed + 2000 + i))
    return tasks
