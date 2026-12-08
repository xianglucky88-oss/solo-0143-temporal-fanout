"""Delivery-side audit metadata and graph-independent aggregation.

A consumer that only receives a :class:`~temporalfanout.sampled.SampledGraph`
can inspect, for every sampled event, the inclusion probability of its
neighborhood design and the total number of legal events in that
neighborhood.  :func:`reproduce_vectors` runs the library's layered
aggregation using only the delivered contexts, blocks and probability
weights -- no original graph is required.
"""

from dataclasses import dataclass, asdict
import json

from .context import Context
from .edge import Edge


@dataclass(frozen=True)
class EventAudit:
    """One sampled event with the design facts of its source neighborhood."""

    depth: int
    target: Context
    position: int
    neighbor: int
    time: int
    inclusion_probability: float
    neighborhood_size: int
    budget: int
    ht_weight: float

    @property
    def probability(self):
        """Alias for ``inclusion_probability``."""
        return self.inclusion_probability

    @property
    def total(self):
        """Alias for ``neighborhood_size``."""
        return self.neighborhood_size

    @property
    def event(self):
        """The sampled edge as an :class:`~temporalfanout.edge.Edge`."""
        return Edge(self.target.node, self.neighbor, self.time)


@dataclass(frozen=True)
class NeighborhoodAudit:
    """The full design table for one expanded target context at one hop."""

    depth: int
    target: Context
    size: int
    budget: int
    mode: str
    positions: tuple[int, ...]
    probabilities: tuple[float, ...]
    selected: tuple[int, ...]
    selected_probabilities: tuple[float, ...]

    def probability_at(self, position):
        for candidate, probability in zip(self.positions, self.probabilities, strict=True):
            if candidate == position:
                return probability
        raise KeyError(f'position {position} is not a legal candidate of {self.target!r}')

    @property
    def earliest(self):
        return self.positions[0] if self.positions else None

    @property
    def latest(self):
        return self.positions[-1] if self.positions else None


class AuditTrail:
    """Read-only query facade over a delivered sampled graph."""

    def __init__(self, sampled):
        self._sampled = sampled

    @property
    def sampled(self):
        return self._sampled

    @property
    def neighborhoods(self):
        return tuple(self._sampled.neighborhoods)

    @property
    def events(self):
        return tuple(record for block in self._sampled.blocks for record in block.event_audits)

    def neighborhood(self, node, cutoff, depth=None):
        matches = [
            audit for audit in self._sampled.neighborhoods
            if audit.target.node == node and audit.target.cutoff == cutoff
            and (depth is None or audit.depth == depth)
        ]
        if not matches:
            raise KeyError(f'no delivered neighborhood for Context({node}, {cutoff})')
        if len(matches) > 1:
            raise KeyError(f'ambiguous neighborhood for Context({node}, {cutoff}); specify depth')
        return matches[0]

    def event(self, position, *, node=None, cutoff=None, depth=None):
        for record in self.events:
            if record.position != position:
                continue
            if node is not None and record.target.node != node:
                continue
            if cutoff is not None and record.target.cutoff != cutoff:
                continue
            if depth is not None and record.depth != depth:
                continue
            return record
        raise KeyError(f'no delivered sampled event at position {position}')

    def reproduce(self, features, self_weight=0.5):
        """Reproduce the built-in seed vectors from the delivery alone."""
        return reproduce_vectors(self._sampled, features, self_weight)


def reproduce_vectors(sampled, features, self_weight=0.5):
    """Aggregate a delivered sample without touching the source graph.

    This is the same production entry point used by ``embed``; it only
    reads the delivered contexts, blocks (including inclusion-probability
    weights) and the supplied feature table.
    """
    from .aggregation import embed
    return embed(sampled, features, self_weight)


def delivery_payload(sampled):
    """Plain JSON-serializable view of every auditable delivery fact."""
    return {
        'mode': getattr(sampled, 'mode', 'uniform'),
        'root_ids': tuple(sampled.root_ids),
        'contexts': [{'node': context.node, 'cutoff': context.cutoff}
                     for context in sampled.contexts],
        'blocks': [
            {
                'targets': tuple(block.targets),
                'offsets': tuple(block.offsets),
                'neighbors': tuple(block.neighbors),
                'edge_positions': tuple(block.edge_positions),
                'weighted': bool(block.weighted),
                'probabilities': tuple(block.probabilities),
                'weights': tuple(block.weights),
                'events': [asdict(record) | {'target': asdict(record.target)}
                           for record in block.event_audits],
            }
            for block in sampled.blocks
        ],
        'neighborhoods': [
            {
                'depth': audit.depth,
                'target': {'node': audit.target.node, 'cutoff': audit.target.cutoff},
                'size': audit.size,
                'budget': audit.budget,
                'mode': audit.mode,
                'positions': tuple(audit.positions),
                'probabilities': tuple(audit.probabilities),
                'selected': tuple(audit.selected),
                'selected_probabilities': tuple(audit.selected_probabilities),
            }
            for audit in sampled.neighborhoods
        ],
    }


def delivery_json(sampled, *, indent=2):
    """Serialize the auditable delivery to deterministic JSON text."""
    return json.dumps(delivery_payload(sampled), sort_keys=True, indent=indent)
