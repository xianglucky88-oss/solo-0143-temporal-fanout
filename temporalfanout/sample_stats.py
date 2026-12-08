from dataclasses import dataclass


@dataclass(frozen=True)
class SampleCounts:
    roots: int
    contexts: int
    edges_per_hop: tuple[int, ...]


def counts(sampled):
    return SampleCounts(len(sampled.root_ids), len(sampled.contexts), tuple(len(b.neighbors) for b in sampled.blocks))
