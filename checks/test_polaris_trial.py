import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from fizgig.training.optimizer_metadata import lora_optimizer_problem, parse_optimizer_args
from fizgig.training.polaris_policy import PolarisPolicy
from fizgig.web import queue


class TrialTests(unittest.TestCase):
    def test_four_jobs(self):
        with tempfile.TemporaryDirectory() as folder, patch.object(queue, "QUEUE_FILE", Path(folder)/"q.json"), \
                patch.object(queue, "_q", dict(queue._q, items=[], held=False)):
            draft = dict(OPTIMIZER_TYPE="polaris_me", OPTIMIZER_ARGS="compile=False magnitude_scale=3",
                         LORA_NAME="test", LORA_OUTPUT_DIR=folder, SEED="77", ADAPTIVE_LR=True, SAMPLE_SEED="0")
            jobs = list(queue.polaris_variants(draft))
            queue.add_polaris_batch("krea2", folder, jobs)
            self.assertEqual(len(json.loads(queue.QUEUE_FILE.read_text())), 4)
            with self.assertRaises(ValueError):
                queue.add_polaris_batch("krea2", folder, jobs)
            seen = []

            def launch(item):
                self.assertEqual(item["image_folder"], folder)
                v = item["values"]
                self.assertEqual((v["SEED"], v["SAMPLE_SEED"], v["ADAPTIVE_LR"]), ("77", "1234", False))
                self.assertFalse(lora_optimizer_problem("polaris_me", v["OPTIMIZER_ARGS"]))
                args = parse_optimizer_args(v["OPTIMIZER_ARGS"])
                seen.append((args.get("trial_lr", False), args.get("trial_momentum", False)))
                return True, ""

            for _ in jobs:
                queue.start_next(launch)
            self.assertEqual(seen, [(False, False), (True, False), (False, True), (True, True)])
            self.assertTrue(draft["ADAPTIVE_LR"])
            self.assertEqual(queue.status()["items"], [])

    def test_bounds_and_resume(self):
        for lr, momentum in [(True, False), (False, True), (True, True)]:
            p = PolarisPolicy(lr, momentum, .9)
            p.observe(10, .2)
            p.observe(20, .2)
            self.assertEqual((p.factor, p.beta), (1., .9))
            resumed = PolarisPolicy(lr, momentum, .9)
            resumed.restore(vars(p))
            for step in range(30, 1210, 10):
                resumed.observe(step, .2)
            self.assertEqual((resumed.factor, resumed.beta), (1.25 if lr else 1., .95 if momentum else .9))
            for step in range(1210, 2410, 10):
                resumed.observe(step, -.2)
            self.assertEqual((resumed.factor, resumed.beta), (.5 if lr else 1., .8 if momentum else .9))

    def test_reject_resume(self):
        with self.assertRaises(ValueError):
            list(queue.polaris_variants(dict(OPTIMIZER_TYPE="polaris_me", RESUME_TRAINING="state")))
