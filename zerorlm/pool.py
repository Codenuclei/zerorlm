"""Async rollout staleness controller & KV-cache salt scheduler.

Tracks:
- Policy-version stamping per rollout & per token
- `kv_salt` isolation so updated policies never reuse stale-policy prefix caches
- `max_staleness` dropping / masking
- Prefill:decode token ratio (critical bottleneck for agentic/RLM serving)
- P50 / P95 / P99 rollout latency metrics
"""

from __future__ import annotations

from dataclasses import dataclass, asdict
import hashlib
import math
from typing import Dict, List, Sequence


def make_kv_salt(policy_version: int, task_family: str = "rlm", epoch_tag: str = "v1") -> str:
    """Deterministic prefix-cache salt keyed by policy version."""
    raw = f"{epoch_tag}:{task_family}:pv{policy_version}".encode("utf-8")
    return hashlib.sha256(raw).hexdigest()[:12]


def percentile(values: Sequence[float], p: float) -> float:
    if not values:
        return 0.0
    s = sorted(values)
    if len(s) == 1:
        return s[0]
    idx = (len(s) - 1) * p
    lo, hi = math.floor(idx), math.ceil(idx)
    if lo == hi:
        return s[lo]
    return s[lo] * (hi - idx) + s[hi] * (idx - lo)


@dataclass
class RolloutRecord:
    rollout_id: str
    policy_version_issued: int
    policy_version_completed: int
    policy_version_consumed: int
    prefill_tokens: int
    decode_tokens: int
    sandbox_boot_ms: float
    total_ms: float
    reward: float
    hack_flagged: bool = False
    truncated: bool = False

    @property
    def in_flight_staleness(self) -> int:
        return max(0, self.policy_version_completed - self.policy_version_issued)

    @property
    def in_queue_staleness(self) -> int:
        return max(0, self.policy_version_consumed - self.policy_version_completed)

    @property
    def total_staleness(self) -> int:
        return max(0, self.policy_version_consumed - self.policy_version_issued)


@dataclass
class SchedulerTelemetry:
    total_rollouts: int
    kept_rollouts: int
    dropped_stale: int
    prefill_decode_ratio: float
    sandbox_boot_p50_ms: float
    sandbox_boot_p99_ms: float
    rollout_p50_ms: float
    rollout_p95_ms: float
    rollout_p99_ms: float
    mean_reward_kept: float
    hack_rate: float
    truncation_rate: float
    max_staleness_seen: int

    def to_dict(self) -> Dict:
        return asdict(self)


class AsyncStalenessGate:
    """Decides which completed rollouts enter the trainer batch under async RL."""

    def __init__(self, max_staleness: int = 8) -> None:
        self.max_staleness = max_staleness
        self._records: List[RolloutRecord] = []

    def submit(self, rec: RolloutRecord) -> bool:
        self._records.append(rec)
        return rec.total_staleness <= self.max_staleness

    def summarize(self) -> SchedulerTelemetry:
        if not self._records:
            return SchedulerTelemetry(0, 0, 0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0)
        kept = [r for r in self._records if r.total_staleness <= self.max_staleness]
        tot_pre = sum(r.prefill_tokens for r in self._records)
        tot_dec = max(1, sum(r.decode_tokens for r in self._records))
        boots = [r.sandbox_boot_ms for r in self._records]
        lats = [r.total_ms for r in self._records]
        return SchedulerTelemetry(
            total_rollouts=len(self._records),
            kept_rollouts=len(kept),
            dropped_stale=len(self._records) - len(kept),
            prefill_decode_ratio=tot_pre / tot_dec,
            sandbox_boot_p50_ms=percentile(boots, 0.50),
            sandbox_boot_p99_ms=percentile(boots, 0.99),
            rollout_p50_ms=percentile(lats, 0.50),
            rollout_p95_ms=percentile(lats, 0.95),
            rollout_p99_ms=percentile(lats, 0.99),
            mean_reward_kept=(sum(r.reward for r in kept) / len(kept)) if kept else 0.0,
            hack_rate=sum(1 for r in self._records if r.hack_flagged) / len(self._records),
            truncation_rate=sum(1 for r in self._records if r.truncated) / len(self._records),
            max_staleness_seen=max(r.total_staleness for r in self._records),
        )
