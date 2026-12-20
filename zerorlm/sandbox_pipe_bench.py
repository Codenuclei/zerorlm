"""Prove the real Modal Sandbox RPC bottleneck on RLM multi-turn execution.

Compares three execution patterns on Modal Sandboxes (default minimal image, ~$0.0005):
1. Cold container per turn:   modal.Sandbox.create("python3", "-c", ...)
2. Naive warm exec per turn:  sb.exec("python3", "-c", ...)
3. ZeroRLM persistent daemon: single python3 REPL reading JSON lines over sb.stdin/sb.stdout
"""

from __future__ import annotations

import json
import math
import os
import time
from typing import Dict, List

import modal  # type: ignore

app = modal.App("zerorlm-pipe-bench")

REPL_DAEMON = r"""
import io, json, sys, contextlib, time
state = {"ctx": list(range(1000)), "answer": {"content": "", "ready": False}}
sys.stdout.write(json.dumps({"ready": True}) + "\n")
sys.stdout.flush()
for line in sys.stdin:
    req = json.loads(line)
    if req.get("op") == "exit":
        break
    t0 = time.perf_counter()
    buf = io.StringIO()
    err = None
    try:
        with contextlib.redirect_stdout(buf):
            exec(req["code"], state, state)
    except Exception as e:
        err = repr(e)
    resp = {
        "out": buf.getvalue(),
        "err": err,
        "exec_ms": round((time.perf_counter() - t0) * 1000.0, 3),
    }
    sys.stdout.write(json.dumps(resp) + "\n")
    sys.stdout.flush()
"""


def _pct(vals: List[float], p: float) -> float:
    if not vals:
        return 0.0
    s = sorted(vals)
    idx = (len(s) - 1) * p
    lo, hi = math.floor(idx), math.ceil(idx)
    if lo == hi:
        return s[lo]
    return s[lo] * (hi - idx) + s[hi] * (idx - lo)


@app.local_entrypoint()
def main(n: int = 12, out: str = "results/sandbox_pipe_live.json"):
    t_all = time.perf_counter()

    # 1. Cold create + run
    cold_ms: List[float] = []
    cold_errs = 0
    for i in range(n):
        sb = None
        t0 = time.perf_counter()
        try:
            sb = modal.Sandbox.create(
                "python3", "-c", f"print(sum(x*x for x in range(1000))+{i})",
                app=app, timeout=30,
            )
            sb.wait()
            cold_ms.append((time.perf_counter() - t0) * 1000.0)
        except Exception:
            cold_errs += 1
        finally:
            if sb is not None:
                try:
                    sb.terminate()
                except Exception:
                    pass

    # 2. Naive warm sb.exec per turn
    exec_ms: List[float] = []
    exec_boot_ms = 0.0
    exec_errs = 0
    sb = None
    try:
        tb = time.perf_counter()
        sb = modal.Sandbox.create("sleep", "120", app=app, timeout=120)
        exec_boot_ms = (time.perf_counter() - tb) * 1000.0
        for i in range(n):
            t0 = time.perf_counter()
            p = sb.exec("python3", "-c", f"print(sum(x*x for x in range(1000))+{i})")
            p.wait()
            exec_ms.append((time.perf_counter() - t0) * 1000.0)
    except Exception:
        exec_errs += 1
    finally:
        if sb is not None:
            try:
                sb.terminate()
            except Exception:
                pass

    # 3. Persistent stdin/stdout JSONL REPL daemon inside one warm Sandbox
    pipe_ms: List[float] = []
    pipe_inner_ms: List[float] = []
    pipe_boot_ms = 0.0
    pipe_errs = 0
    sb = None
    try:
        tb = time.perf_counter()
        sb = modal.Sandbox.create("python3", "-u", "-c", REPL_DAEMON, app=app, timeout=120)
        stdout_iter = iter(sb.stdout)
        ready_line = next(stdout_iter)
        _ = json.loads(ready_line)
        pipe_boot_ms = (time.perf_counter() - tb) * 1000.0
        for i in range(n):
            code = f"print(sum(x*x for x in ctx)+{i})"
            t0 = time.perf_counter()
            sb.stdin.write(json.dumps({"op": "exec", "code": code}) + "\n")
            sb.stdin.drain()
            reply = json.loads(next(stdout_iter))
            pipe_ms.append((time.perf_counter() - t0) * 1000.0)
            pipe_inner_ms.append(float(reply["exec_ms"]))
        sb.stdin.write(json.dumps({"op": "exit"}) + "\n")
        sb.stdin.drain()
    except Exception as e:
        pipe_errs += 1
        pipe_err_msg = repr(e)
    else:
        pipe_err_msg = None
    finally:
        if sb is not None:
            try:
                sb.terminate()
            except Exception:
                pass

    c50, e50, p50 = _pct(cold_ms, 0.50), _pct(exec_ms, 0.50), _pct(pipe_ms, 0.50)
    report: Dict = {
        "n_turns": n,
        "cold_create": {
            "ok": len(cold_ms), "errors": cold_errs,
            "p50_ms": round(c50, 1), "p95_ms": round(_pct(cold_ms, 0.95), 1), "p99_ms": round(_pct(cold_ms, 0.99), 1),
        },
        "warm_sb_exec": {
            "boot_ms": round(exec_boot_ms, 1), "ok": len(exec_ms), "errors": exec_errs,
            "p50_ms": round(e50, 1), "p95_ms": round(_pct(exec_ms, 0.95), 1), "p99_ms": round(_pct(exec_ms, 0.99), 1),
        },
        "persistent_repl_pipe": {
            "boot_ms": round(pipe_boot_ms, 1), "ok": len(pipe_ms), "errors": pipe_errs, "err": pipe_err_msg,
            "p50_ms": round(p50, 1), "p95_ms": round(_pct(pipe_ms, 0.95), 1), "p99_ms": round(_pct(pipe_ms, 0.99), 1),
            "inner_exec_p50_ms": round(_pct(pipe_inner_ms, 0.50), 3),
        },
        "speedup_pipe_vs_cold_x": round(c50 / max(1e-3, p50), 2) if (c50 and p50) else 0.0,
        "speedup_pipe_vs_warm_exec_x": round(e50 / max(1e-3, p50), 2) if (e50 and p50) else 0.0,
        "total_elapsed_s": round(time.perf_counter() - t_all, 2),
        "est_cost_usd": round((time.perf_counter() - t_all) * 0.0207 / 3600.0 * 3, 5),
    }
    txt = json.dumps(report, indent=2)
    print(txt)
    if out:
        os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
        with open(out, "w", encoding="utf-8") as f:
            f.write(txt + "\n")
