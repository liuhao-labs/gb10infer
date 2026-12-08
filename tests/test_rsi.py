import contextlib
import io
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import time
import unittest
from unittest.mock import patch

from benchmarks.rsi import http_eval, grade_repeat_prefix
from tools import rsi


def measured(speeds, tokens=(10, 11)):
    return {"version": "test", "waves": [
        {"c": c, "repeat": i, "seconds": len(tokens)/speed, "tokens": len(tokens), "tps": speed,
         "rows": [{"key": "a", "ids": list(tokens), "ttft_ms": 1.0}]}
        for c, repeats in speeds.items() for i, speed in enumerate(repeats)]}


class Scoring(unittest.TestCase):
    def test_requires_every_concurrency_and_separated_trials(self):
        base = measured({1: [100, 105], 8: [500, 500]})
        cases = [({1: [108, 110], 8: [600, 600]}, False), ({1: [112, 120], 8: [499, 520]}, False),
                 ({1: [112, 120], 8: [520, 525]}, True)]
        for speeds, passed in cases:
            with self.subTest(speeds=speeds):
                result = rsi.compare(measured(speeds), base, 3)
                self.assertTrue(result["exact"])
                self.assertEqual(passed, result["cleared_margin"])

    def test_catches_changed_tokens_and_missing_waves(self):
        base = measured({1: [100, 100]})
        raw = measured({1: [200, 200]}, tokens=(10, 12))
        result = rsi.compare(raw, base, 3)
        self.assertFalse(result["exact"])
        self.assertEqual(result["matched_prefix_tokens"], 2)
        self.assertEqual(result["first_error"]["first_divergent_position"], 1)
        raw["waves"].pop()
        with self.assertRaisesRegex(ValueError, "different sets"):
            rsi.compare(raw, base, 3)

    def test_repeated_reference_quality_uses_only_informative_prefixes(self):
        ref = measured({1: [100, 102]}, tokens=(1, 2, 3))["waves"]
        ref[1]["rows"][0]["ids"][-1] = 4
        candidate = measured({1: [100, 102]}, tokens=(1, 2, 7))["waves"]
        job = {"reference": ref, "candidate": candidate}
        self.assertTrue(grade_repeat_prefix.grade(job)["passed"])
        candidate[0]["rows"][0]["ids"][1] = 9
        self.assertFalse(grade_repeat_prefix.grade(job)["passed"])
        ref[1]["rows"][0]["ids"][0] = 9
        self.assertFalse(grade_repeat_prefix.grade(job)["passed"])

    def test_rejects_incomplete_stream(self):
        response = io.BytesIO(b'data: {"model":"test","choices":[{"index":0,"token_ids":[1]}]}\n')
        with patch.object(http_eval.HTTP, "open", return_value=response), self.assertRaisesRegex(ValueError, "truncated"):
            http_eval.complete({"key": "a", "ids": [2]}, {"served_name": "test", "request_seconds": 1, "vocab_size": 4}, 1)

    def test_failed_holdout_cannot_win_or_be_reused(self):
        with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()):
            run = Path(tmp)
            trial = rsi.rounddir(run, 1)
            trial.mkdir(parents=True)
            (run / "reference").mkdir()
            rsi.save(trial / "decision.json", {"vs_vllm": {"exact": True, "cleared_margin": True}})
            base, fast = measured({1: [100, 100]}), measured({1: [150, 150]})
            state = {"best": 1, "holdout": None}
            with patch.object(rsi, "measure", side_effect=[base, fast, measured({1: [150, 150]})]):
                rsi.verify(run, {"gain_pct": 3}, state, time.monotonic()+20)
            self.assertFalse(state["holdout"]["confirmed"])
            state["best"] = 2
            with self.assertRaisesRegex(ValueError, "different revision"):
                rsi.verify(run, {}, state, time.monotonic()+20)

    def test_bootstrap_slow_keep_improvement_and_confirm(self):
        with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()):
            run = Path(tmp)
            (run / "reference").mkdir()
            cfg, state = {"gain_pct": 3}, {"best": None, "pending": 1, "holdout": None}
            ref = measured({1: [100, 102], 8: [500, 510]})
            slow = measured({1: [50, 52], 8: [200, 202]})
            fast = measured({1: [125, 130], 8: [610, 620]})
            for n, (candidate, expected) in enumerate([(slow, "bootstrap"), (slow, "discarded"), (fast, "improved")], 1):
                trial = rsi.rounddir(run, n)
                trial.mkdir(parents=True)
                rsi.save(trial / "quick.json", candidate)
                state["pending"] = n
                with patch.object(rsi, "measure", return_value=candidate), patch.object(rsi, "profile"):
                    self.assertEqual(rsi.evaluate(run, cfg, state, ref, time.monotonic()+10)["status"], expected)
                self.assertEqual(state["best"], 1 if n <= 2 else 3)
            with patch.object(rsi, "measure", side_effect=[ref, fast, ref]):
                rsi.verify(run, cfg, state, time.monotonic()+10)
            self.assertTrue(state["holdout"]["confirmed"])

    def test_editor_is_blind_and_can_write_its_checkout(self):
        with tempfile.TemporaryDirectory() as tmp:
            run = Path(tmp)
            trial = rsi.rounddir(run, 1)
            repo = trial / "engine"
            repo.mkdir(parents=True)
            (run / "holdout.json").write_text("[1]")
            code = ("from pathlib import Path; assert not Path('../../../holdout.json').exists();"
                    "assert not Path('/dev/nvidia0').exists(); Path('engine.py').write_text('value=1')")
            rsi.run_editor([sys.executable, "-c", code], repo, "", trial/"editor.log", time.monotonic()+8)
            self.assertEqual((repo/"engine.py").read_text(), "value=1")

    def test_interrupted_commit_recovered_and_dirty_edit_retained(self):
        with tempfile.TemporaryDirectory() as tmp:
            run = Path(tmp)
            trial = rsi.rounddir(run, 1)
            trial.mkdir(parents=True)
            repo = trial / "engine"
            subprocess.run(["git", "init", "-q", repo], check=True)
            (repo / "engine.py").write_text("version=1")
            state = {"rounds": 1, "pending": None}
            rsi.recover(run, state)
            self.assertEqual(rsi.read(trial/"decision.json")["status"], "interrupted")
            self.assertEqual(rsi.cmd(["git", "show", "HEAD:engine.py"], cwd=repo), "version=1")
            (trial/"decision.json").unlink()
            rsi.save(trial/"revision.json", {"commit": rsi.cmd(["git", "rev-parse", "HEAD"], cwd=repo)})
            rsi.recover(run, state)
            self.assertEqual(rsi.read(run/"state.json")["pending"], 1)


if __name__ == "__main__":
    unittest.main()
