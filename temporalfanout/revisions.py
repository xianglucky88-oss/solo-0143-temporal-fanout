from collections import OrderedDict
from dataclasses import dataclass, field
from threading import RLock
from uuid import UUID, uuid4

from .edge import Edge
from .feature_history import FeatureHistory, FeatureUpdate
from .graph import TemporalGraph
from .loader import BatchLoader
from .node_ids import positions
from .sampler import Sampler


class StaleRevision(ValueError):
    """The submitted changes refer to a superseded graph revision."""


@dataclass(frozen=True)
class EdgeUpdate:
    event_id: str
    edge: Edge | None

    def __post_init__(self):
        if not isinstance(self.event_id, str) or not self.event_id:
            raise ValueError('edge update requires a stable event ID')
        if self.edge is not None and not isinstance(self.edge, Edge):
            raise ValueError('edge change requires an Edge or explicit retraction')


@dataclass(frozen=True)
class RevisionView:
    revision: int
    graph: TemporalGraph
    features: FeatureHistory
    identity: UUID = field(default_factory=uuid4, init=False, repr=False, compare=False)

    def loader(self, fanouts, *, seed=0, self_weight=0.5):
        return BatchLoader(Sampler(self.graph, fanouts, seed), self.features, self_weight)

    def confluence(self, roots, pattern=None, *extra_relations, relations=None, ordered=True):
        """Page a temporally constrained confluence-path feature query.

        Returns a :class:`~temporalfanout.confluence.ConfluenceReplay` bound to
        this frozen revision; call ``read(page_size=..., batch_size=...)``.
        """
        from .confluence import ConfluenceReplay, resolve_pattern
        spec = resolve_pattern(pattern, relations, extra_relations)
        return ConfluenceReplay(self, roots, spec, ordered=ordered)

    def confluence_vectors(self, roots, pattern=None, *extra_relations, relations=None,
                            ordered=True):
        """Materialize one confluence feature vector per root context."""
        from .confluence import confluence_vectors, resolve_pattern
        spec = resolve_pattern(pattern, relations, extra_relations)
        return confluence_vectors(self, roots, spec, ordered=ordered)


class TemporalLedger:
    """Commit late edge and feature edits together, retaining stable read snapshots."""

    def __init__(self, nodes, *, feature_width, retain=8):
        if any(type(value) is not int or value < 1 for value in (feature_width, retain)):
            raise ValueError('feature width and retention must be positive integers')
        self._nodes = tuple(positions(nodes))
        self._node_set = frozenset(self._nodes)
        self._feature_width, self._retain = feature_width, retain
        self._edges, self._features = {}, {}
        self._revisions = OrderedDict([(0, self._view(0, self._edges, self._features))])
        self._lock = RLock()

    def _view(self, revision, edges, features):
        return RevisionView(revision, TemporalGraph.build(self._nodes, edges.values()),
                            FeatureHistory(features, width=self._feature_width))

    def snapshot(self, revision=None):
        with self._lock:
            latest = next(reversed(self._revisions))
            number = latest if revision is None else revision
            if type(number) is not int or number not in self._revisions:
                raise ValueError(f'unknown or expired graph revision: {revision!r}')
            return self._revisions[number]

    def commit(self, *, expected, edges=(), features=()):
        edge_changes, feature_changes = tuple(edges), tuple(features)
        if type(expected) is not int or expected < 0 or not (edge_changes or feature_changes):
            raise ValueError('commit requires a revision and at least one update')
        with self._lock:
            if expected != next(reversed(self._revisions)):
                raise StaleRevision(f'graph revision {expected} is no longer current')
            pending_edges, pending_features = self._edges.copy(), self._features.copy()
            self._apply_edges(pending_edges, edge_changes)
            self._apply_features(pending_features, feature_changes)
            result = self._view(expected + 1, pending_edges, pending_features)
            self._edges, self._features = pending_edges, pending_features
            self._revisions[result.revision] = result
            if len(self._revisions) > self._retain:
                self._revisions.popitem(last=False)
            return result

    def _apply_edges(self, pending, changes):
        seen = set()
        for change in changes:
            if not isinstance(change, EdgeUpdate) or change.event_id in seen:
                raise ValueError('each edge update must name a different event in the commit')
            seen.add(change.event_id)
            if change.edge is not None:
                if change.edge.source not in self._node_set or change.edge.neighbor not in self._node_set:
                    raise ValueError('edge change references an unknown node')
                pending[change.event_id] = change.edge
            elif change.event_id not in pending:
                raise ValueError('cannot retract an unknown edge event')
            else:
                del pending[change.event_id]

    def _apply_features(self, pending, changes):
        touched = set()
        for change in changes:
            if not isinstance(change, FeatureUpdate) or change.node not in self._node_set:
                raise ValueError('feature change references an unknown node')
            key = (change.node, change.effective)
            if key in touched or (change.vector is not None and len(change.vector) != self._feature_width):
                raise ValueError('duplicate time or incorrect feature width in commit')
            touched.add(key)
            pending[key] = change.vector
