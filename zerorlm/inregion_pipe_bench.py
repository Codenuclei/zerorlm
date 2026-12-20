"""In-region Modal Function -> Sandbox persistent pipe benchmark (no laptop RTT!).

Compares Cold create vs Naive sb.exec vs Persistent stdin/stdout JSONL REPL daemon
running ENTIRELY inside Modal's network fabric (~$0.001, <30s).
"""

from __future__ import annotations

import json
import math
import os
import time
from typing import Dict, List

import modal  # type: ignore

app = modal.App("zerorlm-inregion-pipe")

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
    sys.stdout.write(json.dumps({"out": buf.getvalue(), "err": err, "exec_ms": round((time.perf_counter() - t0) * 1000.0, 3)}) + "\n")
    sys.stdout.flush()
"""


def _pct(vals: List[float], p: float) -> float:
    if not vals:
        return 0.0
    s = sorted(vals)
    idx = (len(s) - 1) * p
    lo, hi = math.floor(idx), math.ceil(idx)
    return s[lo] if lo == hi else s[lo] * (hi - idx) + s[hi] * (idx - lo)


@app.function(timeout=180, scaledown_window=15)
def run_inregion(n: int = 20) -> Dict:
    t_all = time.perf_counter()

    cold_ms: List[float] = []
    cold_errs = 0
    for i in range(min(n, 12)):
        sb = None
        t0 = time.perf_counter()
        try:
            sb = modal.Sandbox.create("python3", "-c", f"print(sum(x*x for x in range(1000))+{i})", app=app, timeout=30)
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

    pipe_ms: List[float] = []
    pipe_inner_ms: List[float] = []
    pipe_boot_ms = 0.0
    pipe_errs = 0
    pipe_err_msg = None
    sb = None
    try:
        tb = time.perf_counter()
        sb = modal.Sandbox.create("python3", "-u", "-c", REPL_DAEMON, app=app, timeout=120)
        it = iter(sb.stdout)
        _ = json.loads(next(it))
        pipe_boot_ms = (time.perf_counter() - tb) * 1000.0
        for i in range(n):
            t0 = time.perf_counter()
            sb.stdin.write(json.dumps({"op": "exec", "code": f"print(sum(x*x for x in ctx)+{i})"}) + "\n")
            sb.stdin.drain()
            rep = json.loads(next(it))
            pipe_ms.append((time.perf_counter() - t0) * 1000.0)
            pipe_inner_ms.append(float(rep["exec_ms"]))
        sb.stdin.write(json.dumps({"op": "exit"}) + "\n")
        sb.stdin.drain()
    except Exception as e:
        pipe_errs += 1
        pipe_err_msg = repr(e)
    finally:
        if sb is not None:
            try:
                sb.terminate()
            except Exception:
                pass

    c50, e50, p50 = _pct(cold_ms, 0.50), _pct(exec_ms, 0.50), _pct(pipe_ms, 0.50)
    return {
        "placement": "in-region (Modal Function -> Modal Sandbox)",
        "n_turns": n,
        "cold_create": {"ok": len(cold_ms), "errors": cold_errs, "p50_ms": round(c50, 1), "p95_ms": round(_pct(cold_ms, 0.95), 1), "p99_ms": round(_pct(cold_ms, 0.99), 1)},
        "warm_sb_exec": {"boot_ms": round(exec_boot_ms, 1), "ok": len(exec_ms), "errors": exec_errs, "p50_ms": round(e50, 1), "p95_ms": round(_pct(exec_ms, 0.95), 1), "p99_ms": round(_pct(exec_ms, 0.99), 1)},
        "persistent_repl_pipe": {"boot_ms": round(pipe_boot_ms, 1), "ok": len(pipe_ms), "errors": pipe_errs, "err": pipe_err_msg, "p50_ms": round(p50, 1), "p95_ms": round(_pct(pipe_ms, 0.95), 1), "p99_ms": round(_pct(pipe_ms, 0.99), 1), "inner_exec_p50_ms": round(_pct(pipe_inner_ms, 0.50), 3)},
        "speedup_pipe_vs_cold_x": round(c50 / max(1e-3, p50), 2) if (c50 and p50) else 0.0,
        "speedup_pipe_vs_warm_exec_x": round(e50 / max(1e-3, p50), 2) if (e50 and p50) else 0.0,
        "total_elapsed_s": round(time.perf_counter() - t_all, 2),
    }


@app.local_entrypoint()
def main(n: int = 20, out: str = "results/sandbox_inregion_live.json"):
    res = run_inregion.remote(n=n)
    txt = json.dumps(res, indent=2)
    print(txt)
    os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
    with open(out, "w", encoding="utf-8") as f:
        f.write(txt + "\n")
