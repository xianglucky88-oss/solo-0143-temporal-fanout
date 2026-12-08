from dataclasses import dataclass
from .context import Context
from .sample_stats import SampleCounts


@dataclass(frozen=True)
class Batch:
    roots: tuple[Context, ...]
    vectors: tuple[tuple[float, ...], ...]
    counts: SampleCounts
