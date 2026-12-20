# Local lifecycle create/status fixture

**Status:** implemented for offline simulation only. This is a proposed local
Python interface for issue #3, not a provider or MCP API. It cannot provision,
start, stop, or inspect a real GPU resource. No provider SDK, network, image
pull, credentials, availability lookup or billing request is used.

Developers can exercise the typed boundary; AI engineers and architects can
review intended resource counts and runtime caps; DevOps and AI SREs can
test a deterministic simulated state before developing failure recovery.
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
unknown status IDs fail closed. No clock or runtime deadline is exercised.

```bash
python -m unittest discover -s tests -p test_lifecycle.py -v
python -m unittest discover -s tests -v
```

Next: explicit mock teardown, failure injection, timeout, retry and cleanup
tests; planned for the following increment. The worker image and actual
provider contract remain unverified. Real provisioning requires a pinned
approved worker image, current documented provider interface, scoped
credentials in secure storage, explicit operator approval of resource
availability, pricing, runtime and budget, and verified teardown. No
external service, live provider integration or measurement is established
by this artifact.
