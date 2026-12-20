"""Trainer-vs-Sampler numerical mismatch diagnostics and async RL estimators.

Covers the exact diagnostic stack used in production async RL:
- Bit-level / tolerance parity checks (`diff 0` rate, max abs diff, mean abs diff)
- Forward KL (trainer || sampler) and importance-sampling ratio diagnostics
- Separation by staleness bin: bin 0 = pure kernel/quant mismatch; bin > 0 = weight lag
- Unclipped REINFORCE Zero IS, PPO/GRPO clipped surrogate, and DDIS double-sided mask
"""

from __future__ import annotations

from dataclasses import dataclass, asdict
import math
from typing import Dict, List, Sequence, Tuple


@dataclass
class TokenSample:
    """Single sampled token logged by rollout engine and rescored by trainer."""

    token_id: int
    logp_rollout: float
    logp_trainer: float
    policy_version_rollout: int
    policy_version_trainer: int
    advantage: float = 0.0

    @property
    def staleness(self) -> int:
        return max(0, self.policy_version_trainer - self.policy_version_rollout)

    @property
    def log_ratio(self) -> float:
        return self.logp_trainer - self.logp_rollout

    @property
    def abs_diff(self) -> float:
        return abs(self.logp_trainer - self.logp_rollout)


@dataclass
class BinStats:
    staleness: int
    count: int
    diff_zero_rate: float
    mean_abs_diff: float
    max_abs_diff: float
    mean_kl_approx: float
    is_ratio_mean: float
    is_ratio_std: float
    is_ratio_p99: float


@dataclass
class MismatchReport:
    total_tokens: int
    diff_zero_tol: float
    overall_diff_zero_rate: float
    overall_mean_abs_diff: float
    overall_max_abs_diff: float
    overall_kl_approx: float
    pure_kernel_mismatch_kl: float
    weight_lag_kl: float
    bins: List[BinStats]
    healthy: bool
    notes: List[str]

    def to_dict(self) -> Dict:
        d = asdict(self)
        return d


def _safe_exp(x: float, max_log: float = 20.0) -> float:
    return math.exp(max(-max_log, min(max_log, x)))


def _percentile(sorted_vals: Sequence[float], p: float) -> float:
    if not sorted_vals:
        return 0.0
    if len(sorted_vals) == 1:
        return sorted_vals[0]
    idx = (len(sorted_vals) - 1) * p
    lo = math.floor(idx)
    hi = math.ceil(idx)
    if lo == hi:
        return sorted_vals[lo]
    return sorted_vals[lo] * (hi - idx) + sorted_vals[hi] * (idx - lo)


def _approx_kl_schulman(logp_trainer: float, logp_rollout: float) -> float:
    """Non-negative unbiased KL estimator k3 = (p_t / p_r - 1) - log(p_t / p_r)."""
    log_r = logp_trainer - logp_rollout
    r = _safe_exp(log_r)
    return max(0.0, (r - 1.0) - log_r)


def analyze_mismatch(
    tokens: Sequence[TokenSample],
    diff_zero_tol: float = 1e-6,
    kl_alert_threshold: float = 0.02,
    max_abs_alert: float = 0.5,
) -> MismatchReport:
    """Split logprob divergence into pure numerical mismatch (bin 0) vs weight lag."""
    if not tokens:
        return MismatchReport(
            total_tokens=0,
            diff_zero_tol=diff_zero_tol,
            overall_diff_zero_rate=1.0,
            overall_mean_abs_diff=0.0,
            overall_max_abs_diff=0.0,
            overall_kl_approx=0.0,
            pure_kernel_mismatch_kl=0.0,
            weight_lag_kl=0.0,
            bins=[],
            healthy=True,
            notes=["no tokens supplied"],
        )

    by_bin: Dict[int, List[TokenSample]] = {}
    for t in tokens:
        by_bin.setdefault(t.staleness, []).append(t)

    bins: List[BinStats] = []
    for s in sorted(by_bin):
        grp = by_bin[s]
        diffs = [g.abs_diff for g in grp]
        kls = [_approx_kl_schulman(g.logp_trainer, g.logp_rollout) for g in grp]
        ratios = sorted(_safe_exp(g.log_ratio) for g in grp)
        r_mean = sum(ratios) / len(ratios)
        r_var = sum((r - r_mean) ** 2 for r in ratios) / len(ratios)
        bins.append(
            BinStats(
                staleness=s,
                count=len(grp),
                diff_zero_rate=sum(1 for d in diffs if d <= diff_zero_tol) / len(diffs),
                mean_abs_diff=sum(diffs) / len(diffs),
                max_abs_diff=max(diffs),
                mean_kl_approx=sum(kls) / len(kls),
                is_ratio_mean=r_mean,
                is_ratio_std=math.sqrt(r_var),
                is_ratio_p99=_percentile(ratios, 0.99),
            )
        )

    all_diffs = [t.abs_diff for t in tokens]
    all_kls = [_approx_kl_schulman(t.logp_trainer, t.logp_rollout) for t in tokens]
    bin0 = next((b for b in bins if b.staleness == 0), None)
    lag_tokens = [t for t in tokens if t.staleness > 0]
    lag_kl = (
        sum(_approx_kl_schulman(t.logp_trainer, t.logp_rollout) for t in lag_tokens) / len(lag_tokens)
        if lag_tokens
        else 0.0
    )
    pure_kl = bin0.mean_kl_approx if bin0 else 0.0
    overall_max = max(all_diffs)

    notes: List[str] = []
    healthy = True
    if bin0 and pure_kl > kl_alert_threshold:
        healthy = False
        notes.append(
            f"bin-0 kernel/quant mismatch KL={pure_kl:.5f} exceeds threshold={kl_alert_threshold}; "
            "align kernels (or enable MoE router replay / match chunk rounding) before scaling async RL"
        )
    if bin0 and bin0.max_abs_diff > max_abs_alert:
        healthy = False
        notes.append(
            f"bin-0 max_abs_diff={bin0.max_abs_diff:.4f} exceeds {max_abs_alert}; check prefix-cache vs miss parity"
        )
    if lag_kl > 5 * kl_alert_threshold:
        notes.append(
            f"weight-lag KL={lag_kl:.5f} elevated; consider tightening max_staleness or faster weight sync"
        )
    if not notes:
        notes.append("trainer-sampler parity healthy across observed staleness bins")

    return MismatchReport(
        total_tokens=len(tokens),
        diff_zero_tol=diff_zero_tol,
        overall_diff_zero_rate=sum(1 for d in all_diffs if d <= diff_zero_tol) / len(all_diffs),
        overall_mean_abs_diff=sum(all_diffs) / len(all_diffs),
        overall_max_abs_diff=overall_max,
        overall_kl_approx=sum(all_kls) / len(all_kls),
        pure_kernel_mismatch_kl=pure_kl,
        weight_lag_kl=lag_kl,
        bins=bins,
        healthy=healthy,
        notes=notes,
    )


def compute_loss_estimators(
    tokens: Sequence[TokenSample],
    ppo_clip_eps: float = 0.2,
    ddis_low: float = 0.8,
    ddis_high: float = 1.25,
    sapo_tau_pos: float = 1.0,
    sapo_tau_neg: float = 1.05,
    cispo_eps_low: float = 0.2,
    cispo_eps_high: float = 0.28,
    max_staleness: int = 8,
    max_is_ratio_cap: float = 100.0,
) -> Dict[str, float]:
    """Compare baseline & late-2026 frontier RL policy-gradient loss estimators on the same batch.

    - reinforce_zero: unclipped token-level IS (vLLM Nov 2026; requires near-zero bin-0 mismatch)
    - sapo:           Soft Adaptive Policy Optimization (smooth asymmetric sigmoid gate; no hard kill)
    - cispo:          Clipped Importance Sampling Policy Optimization (stop-grad clipped IS weight)
    - ddis:           Direct Double-Sided Importance Sampling mask (Z.ai GLM-5 agentic RL)
    - grpo_clipped:   legacy PPO/GRPO hard-clipped surrogate (baseline only)
    """
    if not tokens:
        return {
            "active_frac": 0.0,
            "reinforce_zero_loss": 0.0,
            "sapo_loss": 0.0,
            "cispo_loss": 0.0,
            "ddis_loss": 0.0,
            "ddis_kept_frac": 0.0,
            "grpo_clipped_loss": 0.0,
            "effective_sample_size_ratio": 0.0,
        }

    rz_sum = 0.0
    sapo_sum = 0.0
    cispo_sum = 0.0
    grpo_sum = 0.0
    ddis_sum = 0.0
    active = 0
    ddis_kept = 0
    weights: List[float] = []

    for t in tokens:
        if t.staleness > max_staleness:
            continue
        active += 1
        r = _safe_exp(t.log_ratio)
        r_safe = min(r, max_is_ratio_cap)
        weights.append(r_safe)
        adv = t.advantage

        # 1. REINFORCE Zero: unclipped token-level IS
        rz_sum += -(r_safe * adv)

        # 2. SAPO: smooth asymmetric soft gate f(r) = (4/tau) * sigmoid(tau * (r - 1))
        tau = sapo_tau_pos if adv >= 0.0 else sapo_tau_neg
        z = max(-40.0, min(40.0, tau * (r_safe - 1.0)))
        soft_gate = (4.0 / tau) * (1.0 / (1.0 + math.exp(-z)))
        sapo_sum += -(soft_gate * adv)

        # 3. CISPO: asymmetric clip-higher IS weight applied to log-prob surrogate
        r_cispo = max(1.0 - cispo_eps_low, min(1.0 + cispo_eps_high, r))
        cispo_sum += -(r_cispo * t.logp_trainer * adv)

        # 4. Legacy GRPO / PPO hard-clipped surrogate (baseline)
        r_clip = max(1.0 - ppo_clip_eps, min(1.0 + ppo_clip_eps, r))
        grpo_sum += -min(r * adv, r_clip * adv)

        # 5. DDIS: keep token iff rho in (ddis_low, ddis_high)
        if ddis_low < r < ddis_high:
            ddis_kept += 1
            ddis_sum += -(r * adv)

    if active == 0:
        return {
            "active_frac": 0.0,
            "reinforce_zero_loss": 0.0,
            "sapo_loss": 0.0,
            "cispo_loss": 0.0,
            "ddis_loss": 0.0,
            "ddis_kept_frac": 0.0,
            "grpo_clipped_loss": 0.0,
            "effective_sample_size_ratio": 0.0,
        }

    w_sum = sum(weights)
    w_sq = sum(w * w for w in weights)
    ess_ratio = ((w_sum * w_sum) / w_sq) / active if w_sq > 0 else 0.0

    return {
        "active_frac": active / len(tokens),
        "reinforce_zero_loss": rz_sum / active,
        "sapo_loss": sapo_sum / active,
        "cispo_loss": cispo_sum / active,
        "ddis_loss": (ddis_sum / ddis_kept) if ddis_kept > 0 else 0.0,
        "ddis_kept_frac": ddis_kept / active,
        "grpo_clipped_loss": grpo_sum / active,
        "effective_sample_size_ratio": ess_ratio,
    }


def gspo_sequence_ratio(log_ratios: Sequence[float]) -> float:
    """GSPO sequence-level importance ratio (geometric mean across tokens; cuts MoE variance)."""
    if not log_ratios:
        return 1.0
    return _safe_exp(sum(log_ratios) / len(log_ratios))


def dr_grpo_advantages(rewards: Sequence[float]) -> Tuple[List[float], bool]:
    """Dr. GRPO unbiased centering WITHOUT std-dev division (removes length/variance distortion)."""
    if not rewards:
        return [], True
    mean = sum(rewards) / len(rewards)
    var = sum((r - mean) ** 2 for r in rewards) / len(rewards)
    return [r - mean for r in rewards], (var < 1e-12)


def group_advantages(rewards: Sequence[float]) -> Tuple[List[float], bool]:
    """Compute group-relative advantages; flags zero-variance collapse."""
    if not rewards:
        return [], True
    mean = sum(rewards) / len(rewards)
    var = sum((r - mean) ** 2 for r in rewards) / len(rewards)
    if var < 1e-12:
        return [0.0 for _ in rewards], True
    std = math.sqrt(var)
    return [(r - mean) / std for r in rewards], False
