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

    def test_explicit_simulated_deadline_requires_cleanup(self):
        adapter = FakeLifecycle()
        record = adapter.create(request(max_minutes=3))
        before = adapter.advance_minutes(record.fixture_id, 2)
        self.assertEqual((before.state, before.elapsed_minutes), ("mock_created", 2))
        expired = adapter.advance_minutes(record.fixture_id, 1)
        self.assertEqual((expired.state, expired.elapsed_minutes), ("mock_cleanup_pending", 3))
        self.assertEqual(expired.cleanup_attempts, 0)
        self.assertIsNone(expired.last_cleanup_error)
        self.assertEqual(adapter.status(record.fixture_id), expired)
        with self.assertRaises(ValueError):
            adapter.advance_minutes(record.fixture_id, 1)
        self.assertEqual(adapter.teardown(record.fixture_id).state, "mock_torn_down")

    def test_clock_cannot_exceed_workload_cap(self):
        adapter = FakeLifecycle()
        record = adapter.create(request(max_minutes=1))
        expired = adapter.advance_minutes(record.fixture_id, 60)
        self.assertEqual((expired.state, expired.elapsed_minutes), ("mock_cleanup_pending", 1))

    def test_invalid_clock_inputs_do_not_change_state(self):
        adapter = FakeLifecycle()
        record = adapter.create(request())
        for minutes in (0, 61, -1, True, 1.5, "1", None):
            with self.subTest(minutes=minutes), self.assertRaises(ValueError):
                adapter.advance_minutes(record.fixture_id, minutes)
            self.assertEqual(adapter.status(record.fixture_id), record)

    def test_teardown_is_idempotent_and_retains_simulation_flags(self):
        adapter = FakeLifecycle()
        record = adapter.create(request())
        done = adapter.teardown(record.fixture_id)
        self.assertEqual((done.state, done.cleanup_attempts), ("mock_torn_down", 1))
        self.assertEqual(adapter.status(record.fixture_id), done)
        self.assertEqual(adapter.teardown(record.fixture_id), done)
        self.assertEqual(adapter.teardown(record.fixture_id, outcome="timeout"), done)
        self.assertEqual(record.state, "mock_created")
        self.assertTrue(done.simulated)
        self.assertFalse(done.provisioned)
        self.assertFalse(done.publication_eligible)
        self.assertIsNone(done.currency_cost)
        with self.assertRaises(ValueError):
            adapter.create(request())
        with self.assertRaises(ValueError):
            adapter.advance_minutes(record.fixture_id, 1)

    def test_timeout_partial_failure_then_success_on_last_attempt(self):
        adapter = FakeLifecycle()
        record = adapter.create(request())
        pending = adapter.teardown(record.fixture_id, outcome="timeout")
        self.assertEqual((pending.state, pending.cleanup_attempts, pending.last_cleanup_error),
                         ("mock_cleanup_pending", 1, "timeout"))
        with self.assertRaises(ValueError):
            adapter.advance_minutes(record.fixture_id, 1)
        partial = adapter.teardown(record.fixture_id, outcome="partial_failure")
        self.assertEqual((partial.state, partial.cleanup_attempts, partial.last_cleanup_error),
                         ("mock_cleanup_pending", 2, "partial_failure"))
        done = adapter.teardown(record.fixture_id)
        self.assertEqual((done.state, done.cleanup_attempts, done.last_cleanup_error),
                         ("mock_torn_down", 3, None))
        self.assertEqual(adapter.status(record.fixture_id), done)

    def test_failed_last_attempt_requires_manual_review(self):
        adapter = FakeLifecycle()
        record = adapter.create(request())
        for attempt in range(1, 4):
            failed = adapter.teardown(record.fixture_id, outcome="timeout")
            self.assertEqual(failed.cleanup_attempts, attempt)
        self.assertEqual(failed.state, "mock_cleanup_exhausted")
        self.assertEqual(failed.last_cleanup_error, "timeout")
        with self.assertRaisesRegex(ValueError, "retry limit reached"):
            adapter.teardown(record.fixture_id)
        with self.assertRaises(ValueError):
            adapter.advance_minutes(record.fixture_id, 1)
        with self.assertRaises(ValueError):
            adapter.create(request())
        self.assertEqual(adapter.status(record.fixture_id), failed)
        self.assertFalse(failed.publication_eligible)

    def test_invalid_outcomes_and_unknown_ids_do_not_consume_retry(self):
        adapter = FakeLifecycle()
        record = adapter.create(request())
        for outcome in ("unknown", True, None, ["success"]):
            with self.subTest(outcome=outcome), self.assertRaises(ValueError):
                adapter.teardown(record.fixture_id, outcome=outcome)
        for fixture_id in ("unknown", None):
            with self.subTest(fixture_id=fixture_id), self.assertRaises(ValueError):
                adapter.teardown(fixture_id)
            with self.assertRaises(ValueError):
                adapter.advance_minutes(fixture_id, 1)
        self.assertEqual(adapter.status(record.fixture_id), record)
        empty = FakeLifecycle()
        with self.assertRaises(ValueError):
            empty.teardown(record.fixture_id)
        with self.assertRaises(ValueError):
            empty.advance_minutes(record.fixture_id, 1)


if __name__ == "__main__":
    unittest.main()
