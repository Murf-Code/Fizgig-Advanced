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

            with patch.object(queue, "schedule", side_effect=lambda delay, fn: queue.start_next(fn)), \
                    patch.object(queue.push_notifications, "emit"):
                queue.start_next(launch)
                for i, job in enumerate(jobs):
                    self.assertEqual(len(seen), i + 1)
                    queue.on_run_ended("finished", job["LORA_NAME"], launch)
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

    def test_command_guard(self):
        from types import SimpleNamespace
        raw = dict(OPTIMIZER_TYPE="polaris_me", LORA_NAME="pilot", KREA2_WARMUP_LOOK=True)
        job = list(queue.polaris_variants(raw))[-1]
        self.assertFalse(job["KREA2_WARMUP_LOOK"])
        cmd = ["--optimizer_type", "polaris_me", "--output_name", job["LORA_NAME"],
               "--seed", "42", "--optimizer_args", job["OPTIMIZER_ARGS"]]
        stage = SimpleNamespace(name="Training", cmd=cmd)
        queue.check_polaris_launch(job, {}, [stage])
        for overrides, command in [({"FAMILY_FT": True}, cmd), ({"FAMILY_SLIDER": True}, cmd),
                                   ({}, cmd[:-2]), ({}, cmd[2:]), ({}, cmd + ["--per_image_lr"]),
                                   ({}, cmd[:3] + ["renamed"] + cmd[4:])]:
            stage.cmd = command
            with self.assertRaises(ValueError):
                queue.check_polaris_launch(job, overrides, [stage])

    def test_periodic_sampling(self):
        policy = PolarisPolicy(True, True, .9)
        probes = [i for i in range(1, 101) if policy.due(i)]
        self.assertEqual(sorted(i % 10 for i in probes), list(range(10)))
        self.assertEqual(probes[:3], [4, 17, 30])
        for step in probes:
            policy.observe(step, -1 if step % 10 == 0 else 1)
        self.assertGreater(policy.factor, 1.)

    def test_corrupt_resume(self):
        policy = PolarisPolicy(True, False, .9)
        original = vars(policy).copy()
        for change in (dict(beta=.8), dict(factor=float("nan")), dict(streak=-1), dict(direction=3)):
            with self.assertRaises(ValueError):
                policy.restore({**original, **change})
            self.assertEqual(vars(policy), original)
