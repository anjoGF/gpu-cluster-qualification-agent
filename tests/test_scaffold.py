import json
import tempfile
import unittest
from pathlib import Path
from gpuqual.__main__ import plan, demo, inspect

class ScaffoldTests(unittest.TestCase):
    def config(self):
        return {
            "platform":"runpod", "gpu_types":["H100", "H200"],
            "nodes_per_environment":1, "gpus_per_node":2,
            "max_minutes_per_environment":30, "max_total_gpu_hours":2,
            "repeats":3,
        }

    def test_plan_dry_run(self):
        result = plan(self.config())
        self.assertEqual(result["planned_gpu_hours_upper_bound"], 2)
        self.assertFalse(result["provisioned"])
        self.assertTrue(result["requires_operator_approval"])
        self.assertIsNone(result["currency_cost"])

    def test_guardrails(self):
        for changes in ({"max_total_gpu_hours":1},{"gpus_per_node":0},{"gpu_types":["H100","H100"]},{"max_total_gpu_hours":float("inf")},{"nodes_per_environment":True},{"platform":"unknown"}):
            with self.subTest(changes=changes):
                with self.assertRaises(ValueError):
                    plan(self.config() | changes)

    def test_demo_cannot_publish(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "demo"
            data = demo(p)
            self.assertEqual(data["measurements"], [])
            self.assertFalse(inspect(p / "manifest.json")["publication_eligible"])
            with self.assertRaises(FileExistsError):
                demo(p)

    def test_claimed_measurement_not_sufficient_for_publication(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "manifest.json"
            p.write_text(json.dumps({"status":"measured","publication_eligible":True}))
            self.assertFalse(inspect(p)["publication_eligible"])

if __name__ == "__main__":
    unittest.main()
