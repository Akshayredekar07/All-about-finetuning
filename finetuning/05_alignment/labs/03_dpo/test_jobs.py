"""CPU-only checks for bounded HF workflows; no SDK/network calls."""

import argparse
import unittest

from hf_worker import run_training_workflow, training_command
from launch import build_command


def arguments(**overrides):
    values = dict(stage="train-eval", smoke=False, revision="a" * 40,
                  data_revision="b" * 40, adapter_revision=None, adapter_run=None,
                  max_steps=20, learning_rate=1e-6, eval_rows=50)
    values.update(overrides)
    return argparse.Namespace(**values)


class BoundedJobsTests(unittest.TestCase):
    def test_training_and_eval_limits_reach_worker(self):
        args = arguments()
        script = build_command({"git_repo": "https://example.com/repo", "project_path": "lab"}, args)[2]
        self.assertIn("--max-steps 20 --learning-rate 1e-06 --eval-rows 50", script)
        self.assertEqual(training_command(args), ["train_dpo.py", "--max-steps", "20", "--lr", "1e-06"])

    def test_upload_precedes_evaluation_and_both_models_use_same_rows(self):
        events = []
        run_training_workflow(arguments(), lambda *args: events.append(args),
                              lambda: events.append("upload"), lambda: events.append("reload"))
        self.assertEqual(events[1:3], ["upload", "reload"])
        self.assertEqual(events[3][events[3].index("--limit") + 1], "50")
        self.assertEqual(events[4][events[4].index("--limit") + 1], "50")
        self.assertEqual(events[4][-2:], ("--adapter", "outputs/dpo/final"))

    def test_failure_does_not_start_evaluation(self):
        events = []
        def fail(*args):
            raise RuntimeError("simulated training failure")
        with self.assertRaises(RuntimeError):
            run_training_workflow(arguments(), fail, lambda: events.append("upload"), lambda: events.append("reload"))
        self.assertEqual(events, [])

    def test_invalid_limits_and_stage_misuse_are_refused(self):
        config = {"git_repo": "https://example.com/repo", "project_path": "lab"}
        for change in ({"max_steps": 0}, {"learning_rate": float("nan")},
                       {"stage": "prepare"}, {"smoke": True}):
            with self.subTest(change=change), self.assertRaises(ValueError):
                build_command(config, arguments(**change))


if __name__ == "__main__":
    unittest.main()
