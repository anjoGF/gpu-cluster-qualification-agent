"""Bounded local lifecycle fixtures; no provider calls or resource allocation."""

from dataclasses import dataclass, field, replace
import re
from typing import Literal, Protocol


# Deliberately small fixture-domain limits, not provider limits or availability.
_FIXTURE_GPU_TYPES = ("NVIDIA H100", "NVIDIA H200")
_FIXTURE_ID = "mock-allocation-001"
_MAX_CLEANUP_ATTEMPTS = 3
CleanupOutcome = Literal["success", "timeout", "partial_failure"]
FixtureState = Literal[
    "mock_created", "mock_cleanup_pending", "mock_cleanup_exhausted", "mock_torn_down"
]


def _bounded_int(value: int, lower: int, upper: int, field: str) -> None:
    if type(value) is not int or not lower <= value <= upper:
        raise ValueError(f"{field} must be an integer in [{lower}, {upper}]")


@dataclass(frozen=True)
class LifecycleRequest:
    """One synthetic allocation request, never an authorization to execute."""

    platform: Literal["runpod"]
    gpu_type: Literal["NVIDIA H100", "NVIDIA H200"]
    gpu_count: int
    max_minutes: int
    worker_image_digest: str
    budget_limit_usd_cents: int
    spend_approved: bool = False

    def __post_init__(self) -> None:
        if type(self.platform) is not str or self.platform != "runpod":
            raise ValueError("unsupported fixture platform")
        if type(self.gpu_type) is not str or self.gpu_type not in _FIXTURE_GPU_TYPES:
            raise ValueError("unsupported fixture GPU type")
        _bounded_int(self.gpu_count, 1, 8, "gpu_count")
        _bounded_int(self.max_minutes, 1, 60, "max_minutes")
        _bounded_int(self.budget_limit_usd_cents, 0, 10000, "budget_limit_usd_cents")
        if type(self.worker_image_digest) is not str or not re.fullmatch(
            r"sha256:[0-9a-f]{64}", self.worker_image_digest
        ):
            raise ValueError("worker_image_digest must be a lowercase SHA-256 digest")
        if self.spend_approved is not False:
            raise ValueError("fixture cannot accept live spend approval")


@dataclass(frozen=True)
class FixtureAllocation:
    """A local record; its ID is not a provider resource identifier."""

    fixture_id: str
    request: LifecycleRequest
    state: FixtureState = "mock_created"
    elapsed_minutes: int = 0
    cleanup_attempts: int = 0
    last_cleanup_error: Literal["timeout", "partial_failure"] | None = None
    simulated: Literal[True] = field(init=False, default=True)
    provisioned: Literal[False] = field(init=False, default=False)
    publication_eligible: Literal[False] = field(init=False, default=False)
    currency_cost: None = field(init=False, default=None)


class FixtureLifecycle(Protocol):
    """Local typed lifecycle boundary, not an actual provider API."""

    def create(self, request: LifecycleRequest) -> FixtureAllocation: ...

    def status(self, fixture_id: str) -> FixtureAllocation: ...

    def advance_minutes(self, fixture_id: str, minutes: int) -> FixtureAllocation: ...

    def teardown(
        self, fixture_id: str, *, outcome: CleanupOutcome = "success"
    ) -> FixtureAllocation: ...


class FakeLifecycle:
    """Single-record simulation with explicit clock and injected cleanup outcomes."""

    def __init__(self) -> None:
        self._allocation: FixtureAllocation | None = None

    def create(self, request: LifecycleRequest) -> FixtureAllocation:
        if type(request) is not LifecycleRequest:
            raise ValueError("expected a typed lifecycle request")
        # Keep validation at the execution boundary as well as construction.
        request.__post_init__()
        if self._allocation is not None:
            raise ValueError("fixture already created; repeat creation is not supported")
        self._allocation = FixtureAllocation(fixture_id=_FIXTURE_ID, request=request)
        return self._allocation

    def status(self, fixture_id: str) -> FixtureAllocation:
        if (
            type(fixture_id) is not str
            or self._allocation is None
            or fixture_id != self._allocation.fixture_id
        ):
            raise ValueError("unknown local fixture ID")
        return self._allocation

    def advance_minutes(self, fixture_id: str, minutes: int) -> FixtureAllocation:
        """Advance simulated workload time, never a wall clock or provider timeout."""
        record = self.status(fixture_id)
        _bounded_int(minutes, 1, 60, "minutes")
        if record.state != "mock_created":
            raise ValueError("fixture is not accepting simulated workload time")
        elapsed = min(record.elapsed_minutes + minutes, record.request.max_minutes)
        state = (
            "mock_cleanup_pending"
            if elapsed == record.request.max_minutes
            else "mock_created"
        )
        self._allocation = replace(record, elapsed_minutes=elapsed, state=state)
        return self._allocation

    def teardown(
        self, fixture_id: str, *, outcome: CleanupOutcome = "success"
    ) -> FixtureAllocation:
        """Apply one injected cleanup outcome; successes are idempotent."""
        record = self.status(fixture_id)
        if type(outcome) is not str or outcome not in (
            "success", "timeout", "partial_failure"
        ):
            raise ValueError("unsupported fixture cleanup outcome")
        if record.state == "mock_torn_down":
            return record
        if record.state == "mock_cleanup_exhausted":
            raise ValueError("fixture cleanup retry limit reached; manual review required")

        attempts = record.cleanup_attempts + 1
        if outcome == "success":
            state = "mock_torn_down"
            error = None
        else:
            state = (
                "mock_cleanup_exhausted"
                if attempts == _MAX_CLEANUP_ATTEMPTS
                else "mock_cleanup_pending"
            )
            error = outcome
        self._allocation = replace(
            record, state=state, cleanup_attempts=attempts, last_cleanup_error=error
        )
        return self._allocation
