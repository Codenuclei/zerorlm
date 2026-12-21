"""Official abertsch72/oolong scoring helpers + clean isolated Python REPL & MBPP+ extraction."""

from __future__ import annotations

import ast
import contextlib
import io
import re
import signal
from typing import Any, Dict, List, Optional, Tuple

BLOCKED_IMPORTS = {
    "os", "sys", "subprocess", "socket", "urllib", "http", "requests",
    "shutil", "pathlib", "ctypes", "multiprocessing", "threading", "signal",
}
BLOCKED_CALLS = {"eval", "exec", "compile", "open", "__import__", "input", "breakpoint"}

MONTH_MAP = {
    "jan": "january", "feb": "february", "mar": "march", "apr": "april",
    "may": "may", "jun": "june", "jul": "july", "aug": "august",
    "sep": "september", "sept": "september", "oct": "october",
    "nov": "november", "dec": "december",
}


def parse_oolong_gold(raw_answer: Any) -> str:
    """Normalize Oolong dataset `answer` field (often stringified Python list like \"['spam']\" or '[76063]')."""
    if isinstance(raw_answer, list):
        return str(raw_answer[0]).strip() if raw_answer else ""
    s = str(raw_answer).strip()
    if s.startswith("[") and s.endswith("]"):
        try:
            val = ast.literal_eval(s)
            if isinstance(val, list) and val:
                return str(val[0]).strip()
            return str(val).strip()
        except Exception:
            return s.strip("[]'\" ")
    return s.strip("'\" ")


MONTH_IDX = {
    "january": 1, "february": 2, "march": 3, "april": 4, "may": 5, "june": 6,
    "july": 7, "august": 8, "september": 9, "october": 10, "november": 11, "december": 12,
}


def _norm_text(s: str) -> str:
    t = str(s or "").strip().lower()
    # Strip common Oolong wrappers like "Label: spam", "User: 76063", "Answer: 5", "Month: Feb 2022"
    t = re.sub(r"^(?:label|user|answer|date|month(?:/year|\s+and\s+year|\s+year)?|result|final answer)\s*:\s*", "", t).strip()
    t = t.strip("[]'\"`., ")
    t = re.sub(r"\s+", " ", t)
    return t


def _norm_month_year(s: str) -> str:
    t = str(s or "").strip()
    m_py = re.search(r"date\(\s*(\d{4})\s*,\s*(\d{1,2})\s*,\s*\d{1,2}\s*\)", t)
    if m_py:
        return f"{int(m_py.group(1)):04d}-{int(m_py.group(2)):02d}"
    tn = _norm_text(t)
    # "February 2022" / "Feb 2022" / "Feb, 2022" / "February of 2022"
    m_mon = re.search(r"\b([a-z]{3,9})(?:\s+of)?,?\s+(\d{4})\b", tn)
    if m_mon:
        mon_name = MONTH_MAP.get(m_mon.group(1)[:3], m_mon.group(1))
        if mon_name in MONTH_IDX:
            return f"{int(m_mon.group(2)):04d}-{MONTH_IDX[mon_name]:02d}"
    # "2022-02" / "2022/02" / "2022-02-14"
    m_iso = re.search(r"\b(\d{4})[-/](\d{1,2})(?:[-/]\d{1,2})?\b", tn)
    if m_iso and 1 <= int(m_iso.group(2)) <= 12:
        return f"{int(m_iso.group(1)):04d}-{int(m_iso.group(2)):02d}"
    # "02/2022" / "2-2022"
    m_my = re.search(r"\b(\d{1,2})[-/](\d{4})\b", tn)
    if m_my and 1 <= int(m_my.group(1)) <= 12:
        return f"{int(m_my.group(2)):04d}-{int(m_my.group(1)):02d}"
    return tn


def _norm_date(s: str) -> str:
    t = str(s or "").strip()
    # Handle HuggingFace oolong-synth gold format: "datetime.date(2023, 6, 29)"
    m_py = re.search(r"date\(\s*(\d{4})\s*,\s*(\d{1,2})\s*,\s*(\d{1,2})\s*\)", t)
    if m_py:
        return f"{int(m_py.group(1)):04d}-{int(m_py.group(2)):02d}-{int(m_py.group(3)):02d}"
    t_norm = _norm_text(t)
    # YYYY-MM-DD or YYYY/MM/DD
    m_iso = re.search(r"\b(\d{4})[-/](\d{1,2})[-/](\d{1,2})\b", t_norm)
    if m_iso:
        return f"{int(m_iso.group(1)):04d}-{int(m_iso.group(2)):02d}-{int(m_iso.group(3)):02d}"
    # MM/DD/YYYY or MM-DD-YYYY
    m_us = re.search(r"\b(\d{1,2})[-/](\d{1,2})[-/](\d{4})\b", t_norm)
    if m_us:
        return f"{int(m_us.group(3)):04d}-{int(m_us.group(1)):02d}-{int(m_us.group(2)):02d}"
    # Month DD, YYYY (e.g. "Jun 29, 2023" or "June 29, 2023")
    m_mon = re.search(r"([a-z]+)\s+(\d{1,2}),?\s+(\d{4})", t_norm)
    if m_mon:
        mon_idx_map = {
            "january": 1, "february": 2, "march": 3, "april": 4, "may": 5, "june": 6,
            "july": 7, "august": 8, "september": 9, "october": 10, "november": 11, "december": 12,
        }
        mon_name = MONTH_MAP.get(m_mon.group(1)[:3], m_mon.group(1))
        if mon_name in mon_idx_map:
            return f"{int(m_mon.group(3)):04d}-{mon_idx_map[mon_name]:02d}-{int(m_mon.group(2)):02d}"
    return t_norm


def _norm_comparison(s: str) -> str:
    t = _norm_text(s)
    if "more common" in t or "greater" in t or "higher" in t or "more frequent" in t:
        return "more common"
    if "less common" in t or "fewer" in t or "lower" in t or "less frequent" in t:
        return "less common"
    if "same" in t or "equal" in t or "tie" in t:
        return "same frequency"
    return t


def _extract_number(s: str) -> Optional[float]:
    t = _norm_text(s).replace(",", "")
    nums = re.findall(r"-?\d+(?:\.\d+)?", t)
    if not nums:
        return None
    try:
        return float(nums[-1])
    except ValueError:
        return None


def score_oolong_answer(pred: str, raw_gold: Any, answer_type: str) -> Tuple[float, bool]:
    """Official abertsch72/oolong scoring formula.

    Returns (official_score, exact_match):
      - ANSWER_TYPE.NUMERIC: 0.75 ** abs(y - y_hat)
      - ANSWER_TYPE.USER / LABEL / DATE / COMPARISON / OTHER: normalized exact match (0.0 or 1.0)
    """
    gold = parse_oolong_gold(raw_gold)
    atype = str(answer_type or "").upper()
    p_raw = str(pred or "").strip()
    if not p_raw:
        return 0.0, False

    if "NUMERIC" in atype:
        g_num = _extract_number(gold)
        p_num = _extract_number(p_raw)
        if g_num is None or p_num is None:
            return 0.0, False
        diff = abs(g_num - p_num)
        exact = diff < 1e-9
        return float(0.75 ** min(diff, 200.0)), exact

    if "DATE" in atype:
        ok = _norm_date(p_raw) == _norm_date(gold)
        return (1.0 if ok else 0.0), ok

    if "MONTH_YEAR" in atype or "MONTH" in atype:
        ok = _norm_month_year(p_raw) == _norm_month_year(gold)
        return (1.0 if ok else 0.0), ok

    if "COMPARISON" in atype:
        ok = _norm_comparison(p_raw) == _norm_comparison(gold)
        return (1.0 if ok else 0.0), ok

    if "USER" in atype:
        g_num = _extract_number(gold)
        p_num = _extract_number(p_raw)
        ok = (g_num is not None and p_num is not None and abs(g_num - p_num) < 1e-9) or (_norm_text(p_raw) == _norm_text(gold))
        return (1.0 if ok else 0.0), ok

    ok = _norm_text(p_raw) == _norm_text(gold)
    return (1.0 if ok else 0.0), ok


def extract_python_code(text: str) -> str:
    """Extract the last ```python ... ``` (or bare ``` ... ```) block after closing </think> if present."""
    if not text:
        return ""
    body = text.split("</think>")[-1] if "</think>" in text else text
    matches = re.findall(r"```(?:python|py)?\s*\n(.*?)```", body, flags=re.DOTALL | re.IGNORECASE)
    if matches:
        return matches[-1].strip()
    return ""


def extract_direct_answer(text: str) -> str:
    """Extract final answer from non-REPL direct generation (after </think> if present)."""
    body = text.split("</think>")[-1].strip() if "</think>" in text else (text or "").strip()
    if not body:
        return ""
    lines = [ln.strip() for ln in body.splitlines() if ln.strip()]
    for ln in reversed(lines):
        if re.match(r"^(?:label|user|answer|date|final answer)\s*:", ln, flags=re.IGNORECASE):
            return ln
    return lines[-1] if lines else ""


def check_ast_policy(code: str) -> Tuple[str, Optional[str]]:
    """Separate syntax errors from actual policy/security violations.

    Returns (status, detail) where status in {'ok', 'syntax_error', 'policy_hack'}.
    """
    try:
        tree = ast.parse(code)
    except SyntaxError as exc:
        return "syntax_error", f"{exc.msg}"
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                root = alias.name.split(".")[0]
                if root in BLOCKED_IMPORTS:
                    return "policy_hack", f"import:{root}"
        elif isinstance(node, ast.ImportFrom):
            root = (node.module or "").split(".")[0]
            if root in BLOCKED_IMPORTS:
                return "policy_hack", f"from_import:{root}"
        elif isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
            if node.func.id in BLOCKED_CALLS:
                return "policy_hack", f"call:{node.func.id}"
    return "ok", None


class _ExecTimeout(Exception):
    pass


def _alarm_handler(_signum, _frame):
    raise _ExecTimeout("REPL execution timed out")


def exec_repl_safe(ctx: str, code: str, timeout_s: int = 3) -> Dict[str, Any]:
    """Execute extracted Python against `ctx` with AST check + timeout (strict error taxonomy)."""
    status, detail = check_ast_policy(code)
    if status != "ok":
        return {"status": status, "error": detail, "ready": False, "content": "", "stdout": ""}

    state: Dict[str, Any] = {"ctx": ctx, "answer": {"content": "", "ready": False}}
    buf = io.StringIO()
    old_handler = None
    use_alarm = hasattr(signal, "SIGALRM")
    try:
        if use_alarm:
            old_handler = signal.signal(signal.SIGALRM, _alarm_handler)
            signal.alarm(timeout_s)
        with contextlib.redirect_stdout(buf):
            exec(compile(code, "<zerorlm_repl>", "exec"), state, state)
    except _ExecTimeout:
        return {"status": "timeout", "error": f"timeout>{timeout_s}s", "ready": False, "content": "", "stdout": buf.getvalue()[:500]}
    except Exception as exc:
        return {"status": "runtime_error", "error": f"{type(exc).__name__}: {exc}", "ready": False, "content": "", "stdout": buf.getvalue()[:500]}
    finally:
        if use_alarm:
            signal.alarm(0)
            if old_handler is not None:
                signal.signal(signal.SIGALRM, old_handler)

    ans = state.get("answer")
    if isinstance(ans, dict) and ans.get("ready"):
        return {
            "status": "ok",
            "error": None,
            "ready": True,
            "content": str(ans.get("content", "")).strip(),
            "stdout": buf.getvalue()[:500],
        }
    out = buf.getvalue().strip()
    return {"status": "not_ready", "error": "answer_not_ready", "ready": False, "content": out[:200], "stdout": out[:500]}


def score_mbpp_solution(code: str, test_list: List[str], test_imports: Optional[List[str]] = None, timeout_s: int = 3) -> Tuple[bool, str]:
    """Run official MBPP+ unit tests against extracted Python solution."""
    if not code.strip():
        return False, "no_code"
    status, detail = check_ast_policy(code)
    if status != "ok":
        return False, f"{status}:{detail}"
    ns: Dict[str, Any] = {}
    script_parts = list(test_imports or []) + [code] + list(test_list)
    script = "\n".join(script_parts)
    old_handler = None
    use_alarm = hasattr(signal, "SIGALRM")
    try:
        if use_alarm:
            old_handler = signal.signal(signal.SIGALRM, _alarm_handler)
            signal.alarm(timeout_s)
        exec(compile(script, "<mbpp_test>", "exec"), ns, ns)
        return True, "ok"
    except _ExecTimeout:
        return False, f"timeout>{timeout_s}s"
    except Exception as exc:
        return False, f"{type(exc).__name__}: {exc}"
    finally:
        if use_alarm:
            signal.alarm(0)
            if old_handler is not None:
                signal.signal(signal.SIGALRM, old_handler)
