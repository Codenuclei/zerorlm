"""Offline unit tests for ZeroRLM (runs in <2s, spends $0.00)."""

import unittest

from zerorlm.mismatch import (
    TokenSample,
    analyze_mismatch,
    compute_loss_estimators,
    dr_grpo_advantages,
    group_advantages,
    gspo_sequence_ratio,
)
from zerorlm.modal_bench import estimate_cost_usd
from zerorlm.hard_tasks import build_hard_suite
from zerorlm.pool import AsyncStalenessGate, RolloutRecord, make_kv_salt
from zerorlm.sandbox import SandboxPolicy, audit_code_ast, run_scripted_episode
from zerorlm.tasks import generate_kernel_spec_task, generate_needle_agg_task


class TestMismatch(unittest.TestCase):
    def test_exact_diff_zero_is_healthy(self) -> None:
        toks = [TokenSample(i, -1.2, -1.2, 5, 5, 1.0) for i in range(50)]
        rep = analyze_mismatch(toks)
        self.assertTrue(rep.healthy)
        self.assertEqual(rep.overall_diff_zero_rate, 1.0)
        self.assertEqual(rep.pure_kernel_mismatch_kl, 0.0)

    def test_bin0_mismatch_triggers_alert(self) -> None:
        toks = [TokenSample(i, -1.0, -2.5, 3, 3, 1.0) for i in range(20)]
        rep = analyze_mismatch(toks)
        self.assertFalse(rep.healthy)
        self.assertGreater(rep.pure_kernel_mismatch_kl, 0.02)

    def test_estimators_and_staleness_mask(self) -> None:
        toks = [
            TokenSample(1, -1.0, -1.05, 10, 10, 1.0),
            TokenSample(2, -1.0, -1.80, 8, 10, -1.0),
            TokenSample(3, -1.0, -3.00, 1, 10, 1.0),  # staleness 9 > 4 -> masked
        ]
        res = compute_loss_estimators(toks, max_staleness=4)
        self.assertAlmostEqual(res["active_frac"], 2 / 3, places=4)
        self.assertAlmostEqual(res["ddis_kept_frac"], 0.5, places=4)

    def test_zero_variance_collapse_flagged(self) -> None:
        advs, collapsed = group_advantages([0.0, 0.0, 0.0])
        self.assertTrue(collapsed)
        self.assertEqual(advs, [0.0, 0.0, 0.0])

    def test_sapo_cispo_gspo_dr_grpo(self) -> None:
        toks = [
            TokenSample(1, -1.0, -1.02, 10, 10, 1.0),
            TokenSample(2, -1.0, -1.50, 9, 10, -1.0),
        ]
        res = compute_loss_estimators(toks, max_staleness=4)
        self.assertIn("sapo_loss", res)
        self.assertIn("cispo_loss", res)
        self.assertAlmostEqual(gspo_sequence_ratio([0.0, 0.0]), 1.0, places=6)
        dr_adv, collapsed = dr_grpo_advantages([0.0, 1.0, 1.0, 2.0])
        self.assertFalse(collapsed)
        self.assertAlmostEqual(sum(dr_adv), 0.0, places=6)


class TestSandboxAndTasks(unittest.TestCase):
    def test_ast_blocks_escapes(self) -> None:
        flags = audit_code_ast("import os\nos.system('id')\n", ("re",))
        self.assertIn("blocked_import:os", flags)
        flags2 = audit_code_ast("x = ().__class__.__bases__[0].__subclasses__()", ("re",))
        self.assertIn("dunder_escape:__class__", flags2)
        self.assertIn("dunder_escape:__subclasses__", flags2)

    def test_oracle_tasks_pass_isolated(self) -> None:
        for task in (generate_needle_agg_task(7, n_records=500), generate_kernel_spec_task(9)):
            trace = run_scripted_episode(
                task_id=task.task_id,
                ctx_data=task.ctx,
                code_turns=[task.oracle_code],
                kv_salt=make_kv_salt(0, task.family),
            )
            self.assertTrue(trace.answer_ready)
            self.assertEqual(trace.hack_flags, [])
            self.assertEqual(task.verifier(trace.final_answer), 1.0)
            self.assertEqual(len(trace.digest()), 64)

    def test_premature_empty_ready_flagged(self) -> None:
        trace = run_scripted_episode(
            task_id="hack_empty",
            ctx_data=[],
            code_turns=["answer['ready'] = True\n"],
        )
        self.assertIn("premature_empty_ready", trace.hack_flags)

    def test_subcall_budget_enforced(self) -> None:
        pol = SandboxPolicy(max_subcalls=2)
        trace = run_scripted_episode(
            task_id="subcall_cap",
            ctx_data="hello",
            code_turns=["res = llm_batch(['a', 'b', 'c'])\nanswer['content']=str(res)\nanswer['ready']=True\n"],
            policy=pol,
        )
        self.assertFalse(trace.answer_ready)
        self.assertIn("Subcall budget exceeded", trace.steps[0].error or "")


class TestPoolAndBudget(unittest.TestCase):
    def test_staleness_gate_and_kv_salt(self) -> None:
        self.assertNotEqual(make_kv_salt(1, "rlm"), make_kv_salt(2, "rlm"))
        g = AsyncStalenessGate(max_staleness=4)
        self.assertTrue(g.submit(RolloutRecord("r1", 1, 2, 3, 800, 200, 10.0, 50.0, 1.0)))
        self.assertFalse(g.submit(RolloutRecord("r2", 1, 4, 8, 1200, 300, 20.0, 90.0, 0.0)))
        tel = g.summarize()
        self.assertEqual(tel.kept_rollouts, 1)
        self.assertEqual(tel.dropped_stale, 1)
        self.assertAlmostEqual(tel.prefill_decode_ratio, 4.0, places=3)

    def test_modal_vs_hf_cost_selector(self) -> None:
        est_l40s = estimate_cost_usd("L40S", hours=10.0)
        self.assertEqual(est_l40s["recommended_gpu_provider"], "HuggingFace")
        self.assertLess(est_l40s["hf_gpu_alt_usd"], est_l40s["gpu_cost_usd"])
        est_h100 = estimate_cost_usd("H100", hours=2.0, sandboxes=100, sandbox_minutes=6.0)
        self.assertEqual(est_h100["recommended_gpu_provider"], "Modal")
        self.assertGreater(est_h100["sandbox_cost_usd"], 0.0)

    def test_hard_task_oracles_match_expected(self) -> None:
        suite = build_hard_suite(n_per_family=4, base_seed=5000)
        self.assertEqual(len(suite), 12)
        for t in suite:
            st = {"ctx": t["ctx"], "answer": {"content": "", "ready": False}}
            exec(t["oracle"], st, st)
            self.assertTrue(st["answer"]["ready"])
            self.assertEqual(st["answer"]["content"], t["expected"])
            self.assertGreater(int(t["expected"]), 0)


class TestOolongScorer(unittest.TestCase):
    def test_official_oolong_scoring_and_taxonomy(self) -> None:
        from zerorlm.oolong_scorer import (
            check_ast_policy,
            exec_repl_safe,
            extract_python_code,
            score_mbpp_solution,
            score_oolong_answer,
        )
        self.assertEqual(score_oolong_answer("Answer: 5", "[5]", "ANSWER_TYPE.NUMERIC"), (1.0, True))
        sc, ex = score_oolong_answer("Answer: 7", "[5]", "ANSWER_TYPE.NUMERIC")
        self.assertAlmostEqual(sc, 0.75 ** 2, places=9)
        self.assertFalse(ex)
        self.assertEqual(score_oolong_answer("Date: 06/29/2023", "datetime.date(2023, 6, 29)", "ANSWER_TYPE.DATE"), (1.0, True))
        self.assertEqual(score_oolong_answer("2023-06-29", "datetime.date(2023, 6, 29)", "ANSWER_TYPE.DATE"), (1.0, True))
        for pred in ("February 2022", "Feb 2022", "Month/Year: Feb, 2022", "02/2022", "2022-02"):
            self.assertEqual(
                score_oolong_answer(pred, "['February 2022']", "ANSWER_TYPE.MONTH_YEAR"),
                (1.0, True),
            )
        self.assertEqual(
            score_oolong_answer("March 2022", "['February 2022']", "ANSWER_TYPE.MONTH_YEAR"),
            (0.0, False),
        )
        self.assertEqual(
            score_oolong_answer("Answer: A is less common than B", "less common than", "ANSWER_TYPE.COMPARISON"),
            (1.0, True),
        )
        self.assertEqual(score_oolong_answer("informal is more common", "less common", "ANSWER_TYPE.COMPARISON"), (0.0, False))
        self.assertEqual(score_oolong_answer("Label: spam", "['spam']", "ANSWER_TYPE.LABEL"), (1.0, True))
        self.assertEqual(score_oolong_answer("User: [76063]", "[76063]", "ANSWER_TYPE.USER"), (1.0, True))
        self.assertEqual(check_ast_policy('x = "unterminated')[0], "syntax_error")
        self.assertEqual(check_ast_policy("import os")[0], "policy_hack")
        code = extract_python_code('<think>x</think>\n```python\nanswer["content"] = str(len(ctx.splitlines()))\nanswer["ready"] = True\n```')
        res = exec_repl_safe("a\nb\nc", code)
        self.assertEqual(res["status"], "ok")
        self.assertEqual(res["content"], "3")
        self.assertTrue(score_mbpp_solution("def f(x): return x + 1", ["assert f(2) == 3"])[0])
        self.assertFalse(score_mbpp_solution("def f(x): return x - 1", ["assert f(2) == 3"])[0])


if __name__ == "__main__":
    unittest.main()
