"""Per-root delivery records for a federated batch."""

from dataclasses import dataclass

from ..context import Context
from ..sample_stats import SampleCounts


@dataclass(frozen=True)
class RootResult:
    """One input root, answered independently of every other root."""

    root: Context
    available: bool
    vector: tuple[float, ...] | None = None
    counts: SampleCounts | None = None
    site: str | None = None
    reason: str | None = None
    kind: str = 'ok'


@dataclass(frozen=True)
class FederatedBatch:
    """A batch slice preserving input positions, including unavailable roots."""

    roots: tuple[Context, ...]
    results: tuple[RootResult, ...]

    @property
    def available_results(self):
        return tuple(result for result in self.results if result.available)

    @property
    def unavailable_results(self):
        return tuple(result for result in self.results if not result.available)

    @property
    def vectors(self):
        return tuple(result.vector for result in self.results)
