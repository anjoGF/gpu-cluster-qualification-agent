from dataclasses import asdict, replace
import unittest

from gpuqual.lifecycle import FakeLifecycle, LifecycleRequest


def request(**changes):
    fields = {
        "platform": "runpod",
        "gpu_type": "NVIDIA H100",
        "gpu_count": 2,
        "max_minutes": 30,
        "worker_image_digest": "sha256:" + "0" * 64,
        "budget_limit_usd_cents": 0,
        "spend_approved": False,
    }
    return LifecycleRequest(**(fields | changes))


class LifecycleTests(unittest.TestCase):
    def test_create_and_status_are_same_simulated_record(self):
        adapter = FakeLifecycle()
        record = adapter.create(request())
        self.assertEqual(adapter.status(record.fixture_id), record)
        self.assertEqual(asdict(record)["request"]["gpu_count"], 2)
        self.assertEqual(record.state, "mock_created")
        self.assertTrue(record.simulated)
        self.assertFalse(record.provisioned)
        self.assertFalse(record.publication_eligible)
        self.assertIsNone(record.currency_cost)
        self.assertFalse(record.request.spend_approved)

    def test_simulation_flags_not_constructor_options(self):
        record = FakeLifecycle().create(request())
        for field in ["simulated", "provisioned", "publication_eligible", "currency_cost"]:
            with self.subTest(field=field):
                with self.assertRaises(ValueError):
                    replace(record, **{field: None})

    def test_fixture_boundaries(self):
        for count, minutes, budget in [(1, 1, 0), (8, 60, 10000)]:
            with self.subTest(count=count, minutes=minutes, budget=budget):
                r = request(gpu_count=count, max_minutes=minutes, budget_limit_usd_cents=budget)
                self.assertEqual(FakeLifecycle().create(r).request, r)

    def test_reject_invalid_counts_times_and_budgets(self):
        for field, values in {
            "gpu_count": [0, 9, True, 2.0, "2", None],
            "max_minutes": [0, 61, False, 30.0, "30", None],
            "budget_limit_usd_cents": [-1, 10001, True, 1.0, float("nan"), None],
        }.items():
            for value in values:
                with self.subTest(field=field, value=value):
                    with self.assertRaises(ValueError):
                        request(**{field: value})

    def test_reject_unrecognized_labels_and_unpinned_image(self):
        for changes in [
            {"platform": "other"}, {"platform": None},
            {"gpu_type": "unlisted"}, {"gpu_type": ["NVIDIA H100"]},
            {"worker_image_digest": "latest"}, {"worker_image_digest": "sha256:" + "a" * 63},
            {"worker_image_digest": "sha256:" + "A" * 64},
            {"worker_image_digest": "sha256:" + "a" * 64 + "\n"},
            {"worker_image_digest": None},
        ]:
            with self.subTest(changes=changes):
                with self.assertRaises(ValueError):
                    request(**changes)

    def test_never_accept_spend_approval(self):
        for value in [True, 0, 1, "false", None]:
            with self.subTest(value=value):
                with self.assertRaises(ValueError):
                    request(spend_approved=value)

    def test_status_unknown_before_and_after_create(self):
        a = FakeLifecycle()
        b = FakeLifecycle()
        record = a.create(request())
        for adapter, fixture_id in [(b, record.fixture_id), (a, "unknown"), (a, None)]:
            with self.subTest(fixture_id=fixture_id):
                with self.assertRaisesRegex(ValueError, "^unknown local fixture ID$"):
                    adapter.status(fixture_id)

    def test_repeat_create_denied_without_replacing_record(self):
        adapter = FakeLifecycle()
        first = adapter.create(request())
        for candidate in [request(), replace(request(), gpu_count=4)]:
            with self.assertRaises(ValueError):
                adapter.create(candidate)
        self.assertEqual(adapter.status(first.fixture_id), first)

    def test_reject_untyped_request(self):
        adapter = FakeLifecycle()
        for obj in [None, {}, asdict(request())]:
            with self.assertRaises(ValueError):
                adapter.create(obj)
        self.assertEqual(adapter.create(request()).state, "mock_created")


if __name__ == "__main__":
    unittest.main()
