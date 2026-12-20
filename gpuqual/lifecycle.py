"""Bounded local lifecycle fixtures; no provider calls or resource allocation."""

from dataclasses import dataclass, field
import re
from typing import Literal, Protocol


# Deliberately small fixture-domain limits, not provider limits or availability.
_FIXTURE_GPU_TYPES = ("NVIDIA H100", "NVIDIA H200")
_FIXTURE_ID = "mock-allocation-001"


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
    state: Literal["mock_created"] = field(init=False, default="mock_created")
    simulated: Literal[True] = field(init=False, default=True)
    provisioned: Literal[False] = field(init=False, default=False)
    publication_eligible: Literal[False] = field(init=False, default=False)
    currency_cost: None = field(init=False, default=None)


class FixtureLifecycle(Protocol):
    """Local typed create/status boundary, not an actual provider API."""

    def create(self, request: LifecycleRequest) -> FixtureAllocation: ...

    def status(self, fixture_id: str) -> FixtureAllocation: ...


class FakeLifecycle:
    """Single-record, in-memory simulation; no retries or teardown yet."""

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
