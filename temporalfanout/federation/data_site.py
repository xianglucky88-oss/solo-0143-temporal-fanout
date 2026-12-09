"""A history-owning site.

Each site keeps the outgoing edges and feature histories of the nodes it owns.
Cross-site edges are allowed: a neighbor may live on another site, but an edge
event is always stored on the home site of its source node. Raw edge events and
feature records never leave the site — pinned views only answer the narrow
queries a fanout needs.
"""

from collections import OrderedDict
from dataclasses import dataclass
from threading import RLock

from ..edge import Edge
from ..feature_history import FeatureHistory, FeatureUpdate
from ..graph import TemporalGraph
from ..node_ids import positions
from ..revisions import EdgeUpdate
from .catalog import SiteCatalog, VersionCoverage
from .errors import SiteOffline, UnknownRevision
from .pinned import PinnedSite


@dataclass(frozen=True)
class _Snapshot:
    revision: int
    graph: TemporalGraph
    features: FeatureHistory
    edges: dict
    feature_updates: dict
    coverage: VersionCoverage


class DataSite:
    """One independently versioned partition of the temporal graph."""

    def __init__(self, site_id, nodes, all_nodes, *, feature_width, retain=8, min_tick=0, initial_horizon=0):
        if not isinstance(site_id, str) or not site_id:
            raise ValueError('site id must be a nonempty string')
        owned = tuple(dict.fromkeys(nodes))
        directory = positions(all_nodes)
        if any(node not in directory for node in owned):
            raise ValueError('owned nodes must belong to the global node directory')
        if any(type(value) is not int or value < 1 for value in (feature_width, retain)):
            raise ValueError('feature width and retention must be positive integers')
        if type(min_tick) is not int or type(initial_horizon) is not int or initial_horizon < min_tick:
            raise ValueError('history window bounds must be integers and ordered')
        self.site_id = site_id
        self._owned = frozenset(owned)
        self._directory = directory
        self._feature_width = feature_width
        self._retain = retain
        self._start = min_tick
        self._online = True
        self._lock = RLock()
        self._edges, self._features = {}, {}
        first = self._snapshot(0, self._edges, self._features, VersionCoverage(0, min_tick, initial_horizon))
        self._snapshots = OrderedDict([(0, first)])

    # -- publication -------------------------------------------------------

    @property
    def online(self):
        return self._online

    def set_online(self, flag):
        self._online = bool(flag)

    @property
    def catalog(self):
        with self._lock:
            return SiteCatalog(self.site_id, self._owned,
                               {revision: snapshot.coverage for revision, snapshot in self._snapshots.items()})

    def pin(self, revision=None):
        with self._lock:
            number = next(reversed(self._snapshots)) if revision is None else revision
            if type(number) is not int or number not in self._snapshots:
                raise UnknownRevision(self.site_id, revision)
            return PinnedSite(self, self._snapshots[number])

    def latest_revision(self):
        with self._lock:
            return next(reversed(self._snapshots))

    # -- revisions ---------------------------------------------------------

    def commit(self, *, expected, as_of, edges=(), features=()):
        edge_changes, feature_changes = tuple(edges), tuple(features)
        if type(expected) is not int or expected < 0 or not (edge_changes or feature_changes):
            raise ValueError('commit requires a revision and at least one update')
        if type(as_of) is not int or as_of < self._start:
            raise ValueError('commit as_of must be an integer inside the site history window')
        with self._lock:
            if expected != next(reversed(self._snapshots)):
                from .errors import FederationError
                raise FederationError(f'site {self.site_id!r}: revision {expected} is no longer current')
            pending_edges, pending_features = self._edges.copy(), self._features.copy()
            self._apply_edges(pending_edges, edge_changes)
            self._apply_features(pending_features, feature_changes)
            horizon = max(self._snapshots[expected].coverage.horizon, as_of + 1)
            snapshot = self._snapshot(expected + 1, pending_edges, pending_features,
                                      VersionCoverage(expected + 1, self._start, horizon))
            self._edges, self._features = pending_edges, pending_features
            self._snapshots[snapshot.revision] = snapshot
            if len(self._snapshots) > self._retain:
                self._snapshots.popitem(last=False)
            return snapshot.revision

    def _snapshot(self, revision, edges, features, coverage):
        graph = TemporalGraph.build(self._directory.keys(), edges.values())
        return _Snapshot(revision, graph, FeatureHistory(features), edges, features, coverage)

    def _apply_edges(self, pending, changes):
        seen = set()
        for change in changes:
            if not isinstance(change, EdgeUpdate) or change.event_id in seen:
                raise ValueError('each edge update must name a different event in the commit')
            seen.add(change.event_id)
            if change.edge is not None:
                edge = change.edge
                if edge.source not in self._owned or edge.neighbor not in self._directory:
                    raise ValueError('edge change leaves the site ownership or node directory')
                pending[change.event_id] = edge
            elif change.event_id not in pending:
                raise ValueError('cannot retract an unknown edge event')
            else:
                del pending[change.event_id]

    def _apply_features(self, pending, changes):
        touched = set()
        for change in changes:
            if not isinstance(change, FeatureUpdate) or change.node not in self._owned:
                raise ValueError('feature change must target a node owned by this site')
            key = (change.node, change.effective)
            if key in touched or (change.vector is not None and len(change.vector) != self._feature_width):
                raise ValueError('duplicate time or incorrect feature width in commit')
            touched.add(key)
            pending[key] = change.vector

    # -- pinned access used by PinnedSite ----------------------------------

    def require_online(self):
        if not self._online:
            raise SiteOffline(self.site_id)
