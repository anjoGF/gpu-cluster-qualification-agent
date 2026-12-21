# Local lifecycle and cleanup fixture

**Status:** implemented for offline simulation only. This is a proposed local
Python interface for issue #3, not a provider or MCP API. It cannot provision,
start, stop, or inspect a real GPU resource. No provider SDK, network, image
pull, credentials, availability lookup or billing request is used.

Developers can exercise the typed boundary; AI engineers and architects can
review intended resource counts and runtime caps; DevOps and AI SREs can
exercise deterministic deadline and failure recovery states.
Sales and product demonstrations must describe this as a simulation.

From the repository root (Python 3.11+, standard library only):

```python
from dataclasses import asdict
from gpuqual.lifecycle import FakeLifecycle, LifecycleRequest

adapter = FakeLifecycle()
request = LifecycleRequest(
    platform="runpod",
    gpu_type="NVIDIA H100",
    gpu_count=2,
    max_minutes=30,
    worker_image_digest="sha256:" + "0" * 64,
    budget_limit_usd_cents=0,
)
created = adapter.create(request)
print(asdict(adapter.status(created.fixture_id)))
```

The digest in this example is fabricated and is **not** an image reference.
The result is `mock_created`, `simulated=True`, `provisioned=False`,
`publication_eligible=False`, and `currency_cost=None`. The budget field
expresses an illustrative USD-cent limit, not a price or an approval. A true
spend approval is deliberately rejected by the fake interface.

The fixture accepts the two existing comparison-plan GPU labels, one to
eight GPUs, one to sixty minutes, and zero to 10000 budget cents. These are
local test-domain limits, not assertions about a provider's inventory,
supported configurations, or pricing. The SHA-256 string is checked for
syntax only; no image existence or compatibility check is performed.
The single synthetic ID is local to one instance; do not treat it as a
provider ID or use it as an authorization mechanism. Repeat creation and
unknown IDs fail closed for all operations.

## Offline expiry and recovery

Continue the example in the same process:

```python
expired = adapter.advance_minutes(created.fixture_id, 30)
assert expired.state == "mock_cleanup_pending"
timed_out = adapter.teardown(created.fixture_id, outcome="timeout")
assert timed_out.state == "mock_cleanup_pending"
partial = adapter.teardown(created.fixture_id, outcome="partial_failure")
assert partial.cleanup_attempts == 2
finished = adapter.teardown(created.fixture_id)
assert finished.state == "mock_torn_down"
assert adapter.teardown(created.fixture_id) == finished
```

- `advance_minutes` is an explicitly injected virtual clock (one to sixty
  minutes per call). It clamps simulated workload time to the request cap
  and marks cleanup pending at expiry; it never sleeps or runs a real timer.
  Pending, exhausted and torn-down records cannot advance workload time.
- Each teardown call simulates exactly one outcome: success, timeout or
  partial failure. A failed attempt records its error and leaves cleanup
  pending. The limit is three total attempts; a third failure enters
  `mock_cleanup_exhausted` and requires manual review. There is no automatic
  retry loop, backoff, real partial allocation or provider status check.
- A simulated successful teardown retains the record, its attempt count and
  the same fixed ID. Further valid teardown calls are idempotent; repeat
  creation remains denied even after teardown to avoid reuse of that ID.
- All records remain simulated, non-provisioned and ineligible for
  publication, with no actual cost. The fake success is not proof that
  real hardware was released.

The fixed three-attempt retry limit and virtual clock are local design
choices for deterministic testing, not provider runtime guarantees. The
in-memory, sequential fixture is not a durable cleanup receipt, full attempt
history or concurrent controller.

```bash
python -m unittest discover -s tests -p test_lifecycle.py -v
python -m unittest discover -s tests -v
```

Virtual deadline, timeout/partial-failure recovery, retry exhaustion,
idempotent teardown and invalid-input paths are covered by local unit tests.
The worker image and actual provider contract remain unverified. Real
provisioning requires a pinned approved worker image, current documented provider interface, scoped
credentials in secure storage, explicit operator approval of resource
availability, pricing, runtime and budget, and verified teardown. No
external service, live provider integration or measurement is established
by this artifact.
