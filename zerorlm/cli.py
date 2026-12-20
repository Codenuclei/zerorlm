"""CLI entrypoint to run ZeroRLM end-to-end locally ($0.00 spent)."""

from __future__ import annotations

import argparse
import json
import os
import random
from typing import List

from .mismatch import TokenSample, analyze_mismatch, compute_loss_estimators
from .pool import AsyncStalenessGate, RolloutRecord, make_kv_salt
from .sandbox import run_scripted_episode
from .tasks import generate_suite


def run_local_demo(n_per_family: int = 3, out_path: str = "results/local_demo.json") -> dict:
    tasks = generate_suite(n_per_family=n_per_family, base_seed=2026)
    gate = AsyncStalenessGate(max_staleness=4)
    traces = []
    rng = random.Random(42)

    for idx, task in enumerate(tasks):
        pv_issued = idx % 3
        pv_done = pv_issued + (1 if idx % 4 == 0 else 0)
        pv_consumed = pv_done + (5 if idx == len(tasks) - 1 else 0)  # force 1 stale drop
        salt = make_kv_salt(pv_issued, task.family)
        trace = run_scripted_episode(
            task_id=task.task_id,
            ctx_data=task.ctx,
            code_turns=[task.oracle_code],
            policy_version=pv_issued,
            kv_salt=salt,
        )
        reward = task.verifier(trace.final_answer) if trace.answer_ready else 0.0
        gate.submit(
            RolloutRecord(
                rollout_id=task.task_id,
                policy_version_issued=pv_issued,
                policy_version_completed=pv_done,
                policy_version_consumed=pv_consumed,
                prefill_tokens=800 + rng.randint(100, 600),
                decode_tokens=200 + rng.randint(40, 180),
                sandbox_boot_ms=12.0 + rng.random() * 20.0,
                total_ms=trace.total_elapsed_ms + 40.0,
                reward=reward,
                hack_flagged=bool(trace.hack_flags),
            )
        )
        traces.append(
            {
                "task_id": task.task_id,
                "family": task.family,
                "reward": reward,
                "answer_ready": trace.answer_ready,
                "hack_flags": trace.hack_flags,
                "trace_sha256": trace.digest()[:16],
                "elapsed_ms": round(trace.total_elapsed_ms, 2),
            }
        )

    # Synthetic mismatch sanity batch separating bin-0 numerical noise vs lag
    tokens: List[TokenSample] = []
    for i in range(400):
        staleness = 0 if i < 200 else (2 if i < 340 else 9)
        lp_r = rng.uniform(-4.0, -0.1)
        drift = rng.gauss(0.0, 1e-4 if staleness == 0 else (0.08 if staleness == 2 else 0.35))
        adv = 1.0 if i % 2 == 0 else -1.0
        tokens.append(
            TokenSample(
                token_id=i % 1000,
                logp_rollout=lp_r,
                logp_trainer=lp_r + drift,
                policy_version_rollout=10 - staleness,
                policy_version_trainer=10,
                advantage=adv,
            )
        )

    report = {
        "tasks_executed": len(traces),
        "oracle_pass_rate": sum(t["reward"] for t in traces) / max(1, len(traces)),
        "scheduler": gate.summarize().to_dict(),
        "mismatch": analyze_mismatch(tokens).to_dict(),
        "loss_estimators": compute_loss_estimators(tokens, max_staleness=4),
        "traces": traces,
    }

    if out_path:
        os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(report, f, indent=2)
    return report


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="ZeroRLM CLI")
    sub = ap.add_subparsers(dest="cmd", required=True)
    d = sub.add_parser("demo", help="Run local isolated sandbox + mismatch demo ($0)")
    d.add_argument("--tasks", type=int, default=3, help="Tasks per family")
    d.add_argument("--out", default="results/local_demo.json")
    args = ap.parse_args(argv)
    if args.cmd == "demo":
        rep = run_local_demo(n_per_family=args.tasks, out_path=args.out)
        print(json.dumps(rep, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
