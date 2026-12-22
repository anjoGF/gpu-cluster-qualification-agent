import copy
import unittest
from gpuqual.evidence import validate_ranks


def fixture():
    # All values are fabricated for deterministic unit tests, not measurements.
    rows = []
    for rank, times in enumerate(([0.25, 0.50], [0.50, 0.25])):
        rows.append({
            "status": "measured_raw_unreviewed", "rank": rank, "world_size": 2,
            "gpu": "fixture-gpu", "torch": "fixture-torch", "cuda": "fixture-cuda",
            "nccl": [2, 0], "dataset_sha256": None, "input_kind": "synthetic_diagnostic",
            "model_parameters": 16,
            "model": {"vocab": 8, "seq": 4, "width": 4, "heads": 2, "layers": 1},
            "training": {"seed": 42, "precision": "fp32", "global_batch": 4,
                         "microbatch": 1, "gradient_accumulation": 2,
                         "warmup_steps": 1, "steps": 2, "optimizer": "AdamW",
                         "learning_rate": 0.001},
            "aggregate_measured_tokens": 32, "sum_slowest_rank_step_seconds": 1.0,
            "aggregate_tokens_per_second": 32.0, "rank_peak_allocated_bytes": 8,
            "rank_peak_reserved_bytes": 16,
            "step_records": [{"step": i + 1, "rank_seconds": t,
                              "slowest_rank_seconds": 0.5, "mean_training_loss": 1.5}
                             for i, t in enumerate(times)],
        })
    return rows


class EvidenceTests(unittest.TestCase):
    def test_fixture_aggregation_never_publishable(self):
        summary = validate_ranks(fixture(), fixture=True)
        self.assertEqual(summary["status"], "offline_fixture_validated")
        self.assertEqual(summary["aggregate_tokens"], 32)
        self.assertEqual(summary["aggregate_tokens_per_second"], 32.0)
        self.assertFalse(summary["publication_eligible"])

    def test_unreviewed_worker_mode_never_publishable(self):
        result = validate_ranks(fixture(), fixture=False)
        self.assertEqual(result["status"], "structurally_consistent_unreviewed")
        self.assertFalse(result["publication_eligible"])

    def test_incomplete_and_duplicate_rank_sets(self):
        for rows in (fixture()[:1], [fixture()[0], copy.deepcopy(fixture()[0])]):
            with self.subTest(rows=rows), self.assertRaises(ValueError):
                validate_ranks(rows, fixture=True)

    def test_reject_mixed_metadata(self):
        for key, value in (("gpu", "different"), ("cuda", "different"), ("dataset_sha256", "a" * 64)):
            rows = fixture()
            rows[1][key] = value
            with self.subTest(key=key), self.assertRaises(ValueError):
                validate_ranks(rows, fixture=True)

    def test_invalid_batch_and_tokens(self):
        rows = fixture()
        for r in rows:
            r["training"]["gradient_accumulation"] = 3
        with self.assertRaises(ValueError):
            validate_ranks(rows, fixture=True)
        rows = fixture()
        rows[1]["aggregate_measured_tokens"] = 33
        with self.assertRaises(ValueError):
            validate_ranks(rows, fixture=True)

    def test_reject_invalid_step_and_reduction(self):
        for key, value in (("step", 9), ("rank_seconds", float("nan")), ("rank_seconds", 10**1000),
                           ("slowest_rank_seconds", 0.3), ("mean_training_loss", 2.0)):
            rows = fixture()
            rows[1]["step_records"][0][key] = value
            with self.subTest(key=key), self.assertRaises(ValueError):
                validate_ranks(rows, fixture=True)

    def test_reject_incorrect_reported_throughput_and_memory(self):
        for key, value in (("aggregate_tokens_per_second", 31), ("rank_peak_allocated_bytes", 17)):
            rows = fixture()
            rows[0][key] = value
            with self.subTest(key=key), self.assertRaises(ValueError):
                validate_ranks(rows, fixture=True)

    def test_missing_real_data_hash(self):
        rows = fixture()
        for r in rows:
            r["input_kind"] = "user_supplied_pretokenized"
        with self.assertRaises(ValueError):
            validate_ranks(rows, fixture=True)

    def test_valid_real_data_schema_still_not_evidence(self):
        rows = fixture()
        for r in rows:
            r["input_kind"] = "user_supplied_pretokenized"
            r["dataset_sha256"] = "a" * 64
        self.assertFalse(validate_ranks(rows, fixture=True)["publication_eligible"])


if __name__ == "__main__":
    unittest.main()
