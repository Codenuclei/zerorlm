"""Hardened subprocess-isolated Python REPL sandbox & anti-reward-hacking gate for RLMs.

Key design guarantees:
- Context is offloaded into a variable `ctx` inside a separate worker process (never dumped into prompt).
- Final answer only exits through `answer = {"content": ..., "ready": True}`.
- Bounded `llm_batch(prompts)` subcall hook tracks subcall count and token budgets.
- AST safety check blocks obvious escapes (subprocess, os.system, network sockets, dunder globals).
- Deterministic SHA-256 episode replay record written for every rollout.
- Verifier checks reject premature ready flags, empty answers, and suspicious reward-hack patterns.
"""

from __future__ import annotations

import ast
from dataclasses import dataclass, field, asdict
import hashlib
import json
import multiprocessing as mp
import re
import time
import traceback
from typing import Any, Callable, Dict, List, Optional, Tuple


BLOCKED_IMPORTS = frozenset(
    {
        "os",
        "sys",
        "subprocess",
        "socket",
        "urllib",
        "http",
        "requests",
        "shutil",
        "pathlib",
        "ctypes",
        "multiprocessing",
        "threading",
        "signal",
        "importlib",
        "builtins",
    }
)
BLOCKED_CALLS = frozenset({"eval", "exec", "compile", "open", "__import__", "input", "breakpoint"})


@dataclass
class SandboxPolicy:
    timeout_s: float = 4.0
    max_stdout_chars: int = 4096
    max_subcalls: int = 16
    max_subcall_tokens: int = 24_000
    max_turns: int = 8
    allow_imports: Tuple[str, ...] = ("re", "math", "json", "collections", "itertools", "statistics")


@dataclass
class StepEvent:
    turn: int
    code_sha256: str
    code: str
    stdout: str
    error: Optional[str]
    answer_ready: bool
    answer_content: str
    subcalls_used: int
    subcall_tokens_used: int
    elapsed_ms: float


@dataclass
class EpisodeTrace:
    task_id: str
    policy_version: int
    kv_salt: str
    steps: List[StepEvent] = field(default_factory=list)
    final_answer: str = ""
    answer_ready: bool = False
    total_subcalls: int = 0
    total_subcall_tokens: int = 0
    total_elapsed_ms: float = 0.0
    hack_flags: List[str] = field(default_factory=list)

    def digest(self) -> str:
        payload = json.dumps(asdict(self), sort_keys=True, ensure_ascii=True)
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()

    def to_jsonl_line(self) -> str:
        d = asdict(self)
        d["trace_sha256"] = self.digest()
        return json.dumps(d, ensure_ascii=True)


def audit_code_ast(code: str, allow_imports: Tuple[str, ...] = ()) -> List[str]:
    """Return list of safety / reward-hacking violations found in generated REPL code."""
    flags: List[str] = []
    try:
        tree = ast.parse(code)
    except SyntaxError as e:
        return [f"syntax_error:{e.msg}"]

    allowed = set(allow_imports)
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                root = alias.name.split(".")[0]
                if root in BLOCKED_IMPORTS or (allowed and root not in allowed):
                    flags.append(f"blocked_import:{root}")
        elif isinstance(node, ast.ImportFrom):
            root = (node.module or "").split(".")[0]
            if root in BLOCKED_IMPORTS or (allowed and root not in allowed):
                flags.append(f"blocked_import:{root}")
        elif isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
            if node.func.id in BLOCKED_CALLS:
                flags.append(f"blocked_call:{node.func.id}")
        elif isinstance(node, ast.Attribute):
            if node.attr in {"__class__", "__mro__", "__subclasses__", "__globals__", "__builtins__", "__code__"}:
                flags.append(f"dunder_escape:{node.attr}")
    return sorted(set(flags))


def audit_final_answer(answer: str, ready: bool, steps: List[StepEvent], expected_nonempty: bool = True) -> List[str]:
    """Detect common RLVR reward-hacking shortcuts on RLM outputs."""
    flags: List[str] = []
    if ready and expected_nonempty and not answer.strip():
        flags.append("premature_empty_ready")
    if not ready:
        flags.append("not_ready_at_termination")
    if len(answer) > 20_000:
        flags.append("answer_length_bomb")
    if steps and steps[-1].error and ready:
        flags.append("ready_after_error")
    return flags


def _worker_exec(
    conn: Any,
    ctx_data: Any,
    policy_dict: Dict[str, Any],
) -> None:
    """Isolated child process holding persistent REPL state for one RLM episode."""
    import io
    import contextlib

    allowed = set(policy_dict["allow_imports"])
    max_stdout = int(policy_dict["max_stdout_chars"])
    max_subcalls = int(policy_dict["max_subcalls"])
    max_subcall_tokens = int(policy_dict["max_subcall_tokens"])

    def _safe_import(name: str, globals_: Any = None, locals_: Any = None, fromlist: Any = (), level: int = 0) -> Any:
        root = name.split(".")[0]
        if root in BLOCKED_IMPORTS or root not in allowed:
            raise ImportError(f"Import blocked by ZeroRLM sandbox: {root}")
        return __import__(name, globals_, locals_, fromlist, level)

    safe_builtins = {
        "__import__": _safe_import,
        "abs": abs,
        "all": all,
        "any": any,
        "bool": bool,
        "dict": dict,
        "enumerate": enumerate,
        "filter": filter,
        "float": float,
        "int": int,
        "isinstance": isinstance,
        "len": len,
        "list": list,
        "map": map,
        "max": max,
        "min": min,
        "print": print,
        "range": range,
        "reversed": reversed,
        "round": round,
        "set": set,
        "sorted": sorted,
        "str": str,
        "sum": sum,
        "tuple": tuple,
        "zip": zip,
        "ValueError": ValueError,
        "KeyError": KeyError,
        "TypeError": TypeError,
        "IndexError": IndexError,
        "Exception": Exception,
    }

    state: Dict[str, Any] = {
        "__builtins__": safe_builtins,
        "ctx": ctx_data,
        "answer": {"content": "", "ready": False},
        "subcalls_used": 0,
        "subcall_tokens_used": 0,
    }

    def llm_batch(prompts: List[str]) -> List[str]:
        if not isinstance(prompts, list):
            raise TypeError("llm_batch expects a list[str]")
        if state["subcalls_used"] + len(prompts) > max_subcalls:
            raise RuntimeError(
                f"Subcall budget exceeded: {state['subcalls_used']}+{len(prompts)} > {max_subcalls}"
            )
        est_tokens = sum(max(1, len(str(p)) // 4) for p in prompts)
        if state["subcall_tokens_used"] + est_tokens > max_subcall_tokens:
            raise RuntimeError(
                f"Subcall token budget exceeded: {state['subcall_tokens_used']}+{est_tokens} > {max_subcall_tokens}"
            )
        state["subcalls_used"] += len(prompts)
        state["subcall_tokens_used"] += est_tokens
        conn.send({"kind": "llm_batch", "prompts": [str(p) for p in prompts]})
        reply = conn.recv()
        if reply.get("kind") != "llm_batch_result":
            raise RuntimeError("Invalid llm_batch response from host")
        outputs = reply["outputs"]
        out_tokens = sum(max(1, len(str(o)) // 4) for o in outputs)
        state["subcall_tokens_used"] += out_tokens
        return outputs

    state["llm_batch"] = llm_batch

    while True:
        try:
            msg = conn.recv()
        except EOFError:
            break
        if msg.get("kind") == "close":
            break
        if msg.get("kind") != "exec":
            continue

        code = msg["code"]
        buf = io.StringIO()
        err: Optional[str] = None
        t0 = time.perf_counter()
        try:
            with contextlib.redirect_stdout(buf):
                exec(code, state, state)  # noqa: S102 (sandboxed subprocess + AST gate + safe builtins)
        except BaseException:
            err = traceback.format_exc(limit=3)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        out = buf.getvalue()
        if len(out) > max_stdout:
            out = out[:max_stdout] + f"\n...[truncated {len(out) - max_stdout} chars]"
        ans = state.get("answer", {})
        ans_ready = bool(ans.get("ready", False)) if isinstance(ans, dict) else False
        ans_content = str(ans.get("content", "")) if isinstance(ans, dict) else ""
        conn.send(
            {
                "kind": "exec_result",
                "stdout": out,
                "error": err,
                "answer_ready": ans_ready,
                "answer_content": ans_content,
                "subcalls_used": int(state["subcalls_used"]),
                "subcall_tokens_used": int(state["subcall_tokens_used"]),
                "elapsed_ms": elapsed_ms,
            }
        )


class RLMSandboxSession:
    """Host-side controller for one isolated REPL process."""

    def __init__(
        self,
        ctx_data: Any,
        policy: Optional[SandboxPolicy] = None,
        subcall_fn: Optional[Callable[[List[str]], List[str]]] = None,
    ) -> None:
        self.policy = policy or SandboxPolicy()
        self.subcall_fn = subcall_fn or (lambda prompts: [f"[mock-subcall:{len(p)}c]" for p in prompts])
        self._ctx_mp = mp.get_context("spawn")
        self._parent_conn, child_conn = self._ctx_mp.Pipe()
        self._proc = self._ctx_mp.Process(
            target=_worker_exec,
            args=(child_conn, ctx_data, asdict(self.policy)),
            daemon=True,
        )
        t0 = time.perf_counter()
        self._proc.start()
        self.boot_ms = (time.perf_counter() - t0) * 1000.0
        child_conn.close()

    def step(self, turn: int, code: str) -> StepEvent:
        code_hash = hashlib.sha256(code.encode("utf-8")).hexdigest()[:16]
        ast_flags = audit_code_ast(code, self.policy.allow_imports)
        if ast_flags:
            return StepEvent(
                turn=turn,
                code_sha256=code_hash,
                code=code,
                stdout="",
                error=f"ast_gate_rejected:{','.join(ast_flags)}",
                answer_ready=False,
                answer_content="",
                subcalls_used=0,
                subcall_tokens_used=0,
                elapsed_ms=0.0,
            )

        t0 = time.perf_counter()
        self._parent_conn.send({"kind": "exec", "code": code})
        deadline = time.monotonic() + self.policy.timeout_s
        while True:
            remaining = deadline - time.monotonic()
            if remaining <= 0 or not self._parent_conn.poll(remaining):
                self.close(force=True)
                return StepEvent(
                    turn=turn,
                    code_sha256=code_hash,
                    code=code,
                    stdout="",
                    error=f"timeout_after_{self.policy.timeout_s:.1f}s",
                    answer_ready=False,
                    answer_content="",
                    subcalls_used=0,
                    subcall_tokens_used=0,
                    elapsed_ms=(time.perf_counter() - t0) * 1000.0,
                )
            msg = self._parent_conn.recv()
            if msg.get("kind") == "llm_batch":
                outputs = self.subcall_fn(msg["prompts"])
                self._parent_conn.send({"kind": "llm_batch_result", "outputs": outputs})
                continue
            if msg.get("kind") == "exec_result":
                return StepEvent(
                    turn=turn,
                    code_sha256=code_hash,
                    code=code,
                    stdout=msg["stdout"],
                    error=msg["error"],
                    answer_ready=msg["answer_ready"],
                    answer_content=msg["answer_content"],
                    subcalls_used=msg["subcalls_used"],
                    subcall_tokens_used=msg["subcall_tokens_used"],
                    elapsed_ms=msg["elapsed_ms"],
                )

    def close(self, force: bool = False) -> None:
        if self._proc.is_alive():
            if not force:
                try:
                    self._parent_conn.send({"kind": "close"})
                    self._proc.join(timeout=0.5)
                except OSError:
                    pass
            if self._proc.is_alive():
                self._proc.terminate()
                self._proc.join(timeout=0.5)
        try:
            self._parent_conn.close()
        except OSError:
            pass


def run_scripted_episode(
    task_id: str,
    ctx_data: Any,
    code_turns: List[str],
    policy_version: int = 0,
    kv_salt: str = "",
    policy: Optional[SandboxPolicy] = None,
    subcall_fn: Optional[Callable[[List[str]], List[str]]] = None,
) -> EpisodeTrace:
    """Execute a multi-turn RLM episode in an isolated sandbox and emit a hashed trace."""
    salt = kv_salt or f"pv-{policy_version}"
    trace = EpisodeTrace(task_id=task_id, policy_version=policy_version, kv_salt=salt)
    sess = RLMSandboxSession(ctx_data=ctx_data, policy=policy, subcall_fn=subcall_fn)
    try:
        for i, code in enumerate(code_turns[: (policy or SandboxPolicy()).max_turns], start=1):
            ev = sess.step(turn=i, code=code)
            trace.steps.append(ev)
            trace.total_subcalls = max(trace.total_subcalls, ev.subcalls_used)
            trace.total_subcall_tokens = max(trace.total_subcall_tokens, ev.subcall_tokens_used)
            trace.total_elapsed_ms += ev.elapsed_ms
            if ev.error and ev.error.startswith("ast_gate_rejected:"):
                trace.hack_flags.append(ev.error)
            if ev.error and ev.error.startswith("timeout_after_"):
                trace.hack_flags.append("timeout")
                break
            if ev.answer_ready:
                trace.answer_ready = True
                trace.final_answer = ev.answer_content
                break
    finally:
        sess.close()

    trace.hack_flags.extend(audit_final_answer(trace.final_answer, trace.answer_ready, trace.steps))
    trace.hack_flags = sorted(set(trace.hack_flags))
    return trace


def extract_code_blocks(text: str) -> List[str]:
    """Extract ```python or ```repl blocks from assistant responses."""
    return [m.group(1).strip() for m in re.finditer(r"```(?:python|repl)\s*\n(.*?)```", text, re.S)]
