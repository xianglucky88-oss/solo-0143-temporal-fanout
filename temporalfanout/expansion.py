from dataclasses import dataclass

from .context import Context
from .seeding import random_for


@dataclass(frozen=True)
class ExpandedEdge:
    """One selected edge resolved to a local context and audit facts."""

    local: int
    position: int
    neighbor: int
    time: int
    probability: float


@dataclass(frozen=True)
class ExpandedRow:
    """The expansion of one target context at one hop."""

    target_local: int
    target: Context
    selection: object
    edges: tuple[ExpandedEdge, ...]


def expand_row(graph, table, local, count, seed, depth, policy):
    target = table[local]
    candidates = graph.candidates(target.node, target.cutoff)
    generator = random_for(seed, depth, target)

    def time_of(position):
        return graph.endpoint(position)[1]

    selection = policy.select(candidates, time_of, count, generator)
    edges = []
    for picked in selection.picked:
        neighbor, time = graph.endpoint(picked.position)
        child = table.add(Context(neighbor, time))
        edges.append(ExpandedEdge(child, picked.position, neighbor, time, picked.probability))
    return ExpandedRow(local, target, selection, tuple(edges))
