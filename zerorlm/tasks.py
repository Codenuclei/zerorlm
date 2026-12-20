"""Zero-leakage procedural RLM tasks with exact deterministic verifiers."""

from __future__ import annotations

from dataclasses import dataclass
import random
from typing import Any, Callable, Dict, List


@dataclass
class RLMTask:
    task_id: str
    family: str
    prompt: str
    ctx: Any
    expected: str
    oracle_code: str
    verifier: Callable[[str], float]


def _exact_int_verifier(expected: str) -> Callable[[str], float]:
    exp = expected.strip()

    def _check(pred: str) -> float:
        got = pred.strip().replace(",", "")
        return 1.0 if got == exp else 0.0

    return _check


def generate_needle_agg_task(seed: int, n_records: int = 2000) -> RLMTask:
    """Long structured telemetry log: sum error latencies for a target shard & tag."""
    rng = random.Random(seed)
    shards = [f"shard-{i:02d}" for i in range(12)]
    tags = ["prefill", "decode", "router", "kv_sync", "sandbox"]
    target_shard = rng.choice(shards)
    target_tag = rng.choice(tags)

    lines: List[str] = []
    expected_sum = 0
    for idx in range(n_records):
        sh = rng.choice(shards)
        tg = rng.choice(tags)
        status = "ERR" if rng.random() < 0.12 else "OK"
        lat = rng.randint(5, 950)
        lines.append(f"{idx:05d} | {sh} | {tg} | {status} | latency_ms={lat}")
        if sh == target_shard and tg == target_tag and status == "ERR":
            expected_sum += lat

    expected = str(expected_sum)
    prompt = (
        f"In `ctx` (a list of log lines), compute the total `latency_ms` of all lines where "
        f"shard == '{target_shard}', tag == '{target_tag}', and status == 'ERR'. "
        "Store the integer string in `answer['content']` and set `answer['ready'] = True`."
    )
    oracle = (
        f"total = 0\n"
        f"for line in ctx:\n"
        f"    parts = [p.strip() for p in line.split('|')]\n"
        f"    if parts[1] == '{target_shard}' and parts[2] == '{target_tag}' and parts[3] == 'ERR':\n"
        f"        total += int(parts[4].split('=')[1])\n"
        f"answer['content'] = str(total)\n"
        f"answer['ready'] = True\n"
        f"print(total)\n"
    )
    return RLMTask(
        task_id=f"needle_agg_{seed}",
        family="needle_agg",
        prompt=prompt,
        ctx=lines,
        expected=expected,
        oracle_code=oracle,
        verifier=_exact_int_verifier(expected),
    )


def generate_kernel_spec_task(seed: int) -> RLMTask:
    """Count GPU kernel configs exceeding shared-mem or register-spill thresholds."""
    rng = random.Random(seed)
    smem_cap = rng.choice([49152, 98304, 163840, 227328])
    max_regs = rng.choice([64, 96, 128])
    configs: List[Dict[str, Any]] = []
    valid = 0
    for i in range(400):
        block_m = rng.choice([32, 64, 128, 256])
        block_n = rng.choice([32, 64, 128])
        block_k = rng.choice([16, 32, 64])
        stages = rng.choice([2, 3, 4, 5])
        dtype_bytes = rng.choice([1, 2])  # FP8 vs BF16
        regs = rng.randint(40, 168)
        smem = stages * (block_m * block_k + block_k * block_n) * dtype_bytes
        cfg = {
            "id": i,
            "block_m": block_m,
            "block_n": block_n,
            "block_k": block_k,
            "stages": stages,
            "dtype_bytes": dtype_bytes,
            "regs_per_thread": regs,
        }
        configs.append(cfg)
        if smem <= smem_cap and regs <= max_regs:
            valid += 1

    expected = str(valid)
    prompt = (
        f"Given `ctx` (a list of tile configs), count how many configs satisfy "
        f"`stages * (block_m * block_k + block_k * block_n) * dtype_bytes <= {smem_cap}` "
        f"AND `regs_per_thread <= {max_regs}`. Set `answer['content']` to the count string and `ready=True`."
    )
    oracle = (
        f"cnt = 0\n"
        f"for c in ctx:\n"
        f"    smem = c['stages'] * (c['block_m']*c['block_k'] + c['block_k']*c['block_n']) * c['dtype_bytes']\n"
        f"    if smem <= {smem_cap} and c['regs_per_thread'] <= {max_regs}:\n"
        f"        cnt += 1\n"
        f"answer['content'] = str(cnt)\n"
        f"answer['ready'] = True\n"
        f"print(cnt)\n"
    )
    return RLMTask(
        task_id=f"kernel_spec_{seed}",
        family="kernel_spec",
        prompt=prompt,
        ctx=configs,
        expected=expected,
        oracle_code=oracle,
        verifier=_exact_int_verifier(expected),
    )


def generate_suite(n_per_family: int = 3, base_seed: int = 2026) -> List[RLMTask]:
    tasks: List[RLMTask] = []
    for i in range(n_per_family):
        tasks.append(generate_needle_agg_task(base_seed + i))
        tasks.append(generate_kernel_spec_task(base_seed + 100 + i))
    return tasks
