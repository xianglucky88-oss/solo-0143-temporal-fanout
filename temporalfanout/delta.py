from bisect import bisect_left
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Mapping

from .aggregation import embed
from .context import Context
from .edge import Edge
from .feature_join import join_features
from .graph import TemporalGraph
from .layers import apply_layer
from .metering import MeteredFeatures, MeteredGraph
from .plans import Fanouts
from .readout import root_vectors
from .sampler import Sampler

__all__ = ['CorrectionPackage', 'EdgeChange', 'FeatureChange', 'FrozenQuery',
           'IncrementalQuery', 'RootDelta', 'build_correction', 'freeze_query',
           'run_direct', 'UNCHANGED', 'FEATURE_CORRECTED', 'EDGE_CORRECTED']


# --------------------------------------------------------------------------- #
# Frozen artifacts: everything a caller already received when a batch was read.
# --------------------------------------------------------------------------- #

@dataclass(frozen=True)
class RootRecord:
    root: Context
    vector: tuple
    closure: frozenset                        # every context reachable from the root
    hop_events: tuple                         # sampled event ids per hop, in hop order
    selected_ticks: Mapping                   # context -> feature tick used in the old revision
    leaf_vectors: Mapping                     # context -> old feature vector (cached result)


@dataclass(frozen=True)
class FrozenQuery:
    revision: int
    roots: tuple
    fanout_sizes: tuple
    seed: int
    self_weight: float
    feature_width: int
    records: tuple
    base_graph: TemporalGraph = field(repr=False, default=None)

    def positions(self):
        return range(len(self.roots))


def _root_closures(sampled):
    """Map each request position to the contexts its local subgraph can reach."""
    children = {local: set() for local in range(len(sampled.contexts))}
    for block in sampled.blocks:
        for row, target in enumerate(block.targets):
            children[target].update(block.row(row))
    closures = []
    for root_local in sampled.root_ids:
        seen, stack = set(), [root_local]
        while stack:
            local = stack.pop()
            if local in seen:
                continue
            seen.add(local)
            stack.extend(children[local])
        closures.append(frozenset(sampled.contexts[local] for local in seen))
    return closures


def _events_for_root(sampled, root_local):
    """Stable per-hop sampled edge ids for one root, read off a sampled graph."""
    frontier, hops = [root_local], []
    for block, names in zip(sampled.blocks, sampled.event_ids, strict=True):
        edge_ids, next_frontier = [], []
        target_positions = {target: row for row, target in enumerate(block.targets)}
        for target in frontier:
            row = target_positions.get(target)
            if row is None:
                continue
            start, end = block.offsets[row], block.offsets[row + 1]
            for slot in range(start, end):
                edge_ids.append(names[slot])
                next_frontier.append(block.neighbors[slot])
        hops.append(tuple(edge_ids))
        frontier = tuple(dict.fromkeys(next_frontier))
    return tuple(hops)


def freeze_query(view, roots, fanouts, *, seed=0, self_weight=0.5, meter=None):
    """Run the revision query and capture a self-contained frozen result."""
    roots = tuple(roots)
    graph = MeteredGraph(view.graph, meter) if meter is not None else view.graph
    history = MeteredFeatures(view.features, meter) if meter is not None else view.features
    sampled = Sampler(graph, fanouts, seed).sample(roots)
    vectors = embed(sampled, history, self_weight)
    closures = _root_closures(sampled)
    records, width = [], None
    for position, root in enumerate(roots):
        closure = closures[position]
        selected = {context: view.features.selection_for(context) for context in closure}
        leaves = {context: view.features.get_for(context) for context in closure}
        width = len(next(iter(leaves.values()))) if leaves else width
        hop_events = _events_for_root(sampled, sampled.root_ids[position])
        records.append(RootRecord(root, vectors[position], closure, hop_events,
                                  MappingProxyType(selected), MappingProxyType(leaves)))
    return FrozenQuery(view.revision, roots, tuple(fanouts.sizes), seed, self_weight,
                       width, tuple(records), view.graph)


def run_direct(view, roots, fanouts, *, seed=0, self_weight=0.5, meter=None):
    """Query a revision directly, optionally metering every byte read."""
    graph = MeteredGraph(view.graph, meter) if meter is not None else view.graph
    history = MeteredFeatures(view.features, meter) if meter is not None else view.features
    sampled = Sampler(graph, fanouts, seed).sample(tuple(roots))
    return sampled, embed(sampled, history, self_weight)


# --------------------------------------------------------------------------- #
# Correction packages: manifests are always present; payloads are optional.
# --------------------------------------------------------------------------- #

@dataclass(frozen=True)
class EdgeChange:
    event_id: str
    before: Edge | None
    after: Edge | None

    @property
    def retracted(self):
        return self.after is None

    @property
    def inserted(self):
        return self.before is None


@dataclass(frozen=True)
class FeatureChange:
    node: int
    effective: int
    before: tuple | None
    after: tuple | None


@dataclass(frozen=True)
class CorrectionPackage:
    base_revision: int
    target_revision: int
    edge_changes: tuple
    feature_changes: tuple
    adjacency_graph: object = None
    feature_history: object = None
    has_adjacency_payload: bool = False
    has_feature_payload: bool = False


def build_correction(base, target, *, adjacency_payload=False, feature_payload=False):
    """Diff two retained revisions into a package, attaching only asked payloads."""
    if base.revision >= target.revision:
        raise ValueError('correction target must be a newer revision than its base')
    missing = object()
    edge_changes = []
    for event_id in sorted(base.edge_events.keys() | target.edge_events.keys()):
        before = base.edge_events.get(event_id, missing)
        after = target.edge_events.get(event_id, missing)
        if before != after:
            edge_changes.append(EdgeChange(event_id,
                                           None if before is missing else before,
                                           None if after is missing else after))
    feature_changes = []
    for key in sorted(base.feature_records.keys() | target.feature_records.keys()):
        before = base.feature_records.get(key, missing)
        after = target.feature_records.get(key, missing)
        if before != after:
            feature_changes.append(FeatureChange(
                key[0], key[1], None if before is missing else before,
                None if after is missing else after))
    return CorrectionPackage(
        base.revision, target.revision, tuple(edge_changes), tuple(feature_changes),
        target.graph if adjacency_payload else None,
        target.features if feature_payload else None,
        adjacency_payload, feature_payload)


# --------------------------------------------------------------------------- #
# Manifest-only impact analysis (no adjacency or feature payload required).
# --------------------------------------------------------------------------- #

def _edge_visible(edge, context):
    return edge is not None and edge.source == context.node and edge.time < context.cutoff


def _edge_affected(record, package):
    for change in package.edge_changes:
        for edge in (change.before, change.after):
            if edge is not None and any(_edge_visible(edge, context)
                                        for context in record.closure):
                return True
    return False


def _old_ticks(record, node):
    return sorted(tick for context, tick in record.selected_ticks.items()
                  if context.node == node)


def _new_ticks(record, package, node):
    changed = {change.effective for change in package.feature_changes
               if change.node == node}
    return sorted(set(_old_ticks(record, node)) | changed)


def _feature_affected(record, package):
    changed_keys = {(change.node, change.effective) for change in package.feature_changes}
    for context in record.closure:
        old_tick = record.selected_ticks[context]
        # A rewrite at the exact selected (node, tick) always changes the value.
        if (context.node, old_tick) in changed_keys:
            return True
        ticks = _new_ticks(record, package, context.node)
        position = bisect_left(ticks, context.cutoff) - 1
        if (ticks[position] if position >= 0 else None) != old_tick:
            return True
    return False


# --------------------------------------------------------------------------- #
# Incremental query over a frozen batch.
# --------------------------------------------------------------------------- #

UNCHANGED = 'unchanged'
FEATURE_CORRECTED = 'feature_corrected'
EDGE_CORRECTED = 'edge_corrected'


@dataclass(frozen=True)
class RootDelta:
    position: int
    root: Context
    status: str
    vector: tuple
    hop_events: tuple


class _LeafProvider:
    """Feature table for re-aggregation: cached leaves cost no new reads."""

    def __init__(self, query):
        self._query = query
        self._package = query._package
        dirty = query._dirty_contexts()
        self._cache = {context: vector for context, vector in query._leaf_cache.items()
                       if context not in dirty}

    def get_for(self, context):
        if context in self._cache:
            return self._cache[context]
        if not self._package.has_feature_payload:
            raise ValueError('correction package lacks the feature payload for a changed context')
        vector = self._package.feature_history.get_for(context)
        self._cache[context] = vector
        return vector


def _reembed(sampled, provider, self_weight):
    values = join_features(sampled.contexts, provider)
    for block in reversed(sampled.blocks):
        values = apply_layer(block, values, self_weight)
    return root_vectors(sampled.root_ids, values)


class IncrementalQuery:
    """Deliver a new-revision batch by reusing the frozen result wherever valid."""

    def __init__(self, frozen, package):
        if not isinstance(frozen, FrozenQuery):
            raise ValueError('incremental query needs a FrozenQuery')
        if not isinstance(package, CorrectionPackage):
            raise ValueError('incremental query needs a CorrectionPackage')
        if package.base_revision != frozen.revision:
            raise ValueError('correction package is not based on the frozen revision')
        self._frozen = frozen
        self._package = package
        self._leaf_cache = {context: record.leaf_vectors[context]
                            for record in frozen.records for context in record.closure}
        self._edge_affected = tuple(_edge_affected(record, package) for record in frozen.records)
        self._feature_affected = tuple(_feature_affected(record, package)
                                       for record in frozen.records)

    @property
    def statuses(self):
        return tuple(self._status(position) for position in range(len(self._frozen.roots)))

    def _status(self, position):
        if self._edge_affected[position]:
            return EDGE_CORRECTED
        if self._feature_affected[position]:
            return FEATURE_CORRECTED
        return UNCHANGED

    def _dirty_contexts(self):
        """Contexts whose selected feature value changed in the target revision."""
        package = self._package
        changed_keys = {(change.node, change.effective)
                        for change in package.feature_changes}
        dirty = set()
        for record in self._frozen.records:
            for context in record.closure:
                old_tick = record.selected_ticks[context]
                if (context.node, old_tick) in changed_keys:
                    dirty.add(context)
                    continue
                ticks = _new_ticks(record, package, context.node)
                position = bisect_left(ticks, context.cutoff) - 1
                new_tick = ticks[position] if position >= 0 else None
                if new_tick != old_tick:
                    dirty.add(context)
        return frozenset(dirty)

    def read(self, positions=None):
        if positions is None:
            positions = range(len(self._frozen.roots))
        positions = tuple(positions)
        bound = len(self._frozen.roots)
        if any(type(position) is not int or not 0 <= position < bound
               for position in positions):
            raise ValueError('read positions must be valid frozen-batch indices')
        if len(set(positions)) != len(positions):
            raise ValueError('read positions must not repeat')
        frozen = self._frozen
        deltas, feature_targets, edge_targets = [], [], []
        for position in positions:
            status = self._status(position)
            record = frozen.records[position]
            if status == UNCHANGED:
                deltas.append(RootDelta(position, record.root, status, record.vector,
                                        record.hop_events))
            elif status == FEATURE_CORRECTED:
                feature_targets.append(position)
            else:
                edge_targets.append(position)
        if feature_targets:
            deltas.extend(self._read_features(feature_targets))
        if edge_targets:
            deltas.extend(self._read_edges(edge_targets))
        return tuple(sorted(deltas, key=lambda delta: delta.position))

    def _read_features(self, positions):
        frozen = self._frozen
        if not self._package.has_feature_payload:
            raise ValueError('feature payload required for feature-corrected roots')
        provider = _LeafProvider(self)
        sampler = Sampler(frozen.base_graph, Fanouts(frozen.fanout_sizes), frozen.seed)
        roots = tuple(frozen.records[position].root for position in positions)
        sampled = sampler.sample(roots)
        vectors = _reembed(sampled, provider, frozen.self_weight)
        out = []
        for slot, position in enumerate(positions):
            hop_events = _events_for_root(sampled, sampled.root_ids[slot])
            out.append(RootDelta(position, frozen.records[position].root,
                                 FEATURE_CORRECTED, vectors[slot], hop_events))
        return out

    def _read_edges(self, positions):
        frozen, package = self._frozen, self._package
        if not package.has_adjacency_payload:
            raise ValueError('adjacency payload required for edge-corrected roots')
        provider = _LeafProvider(self)
        sampler = Sampler(package.adjacency_graph, Fanouts(frozen.fanout_sizes), frozen.seed)
        out = []
        for position in positions:
            root = frozen.records[position].root
            sampled = sampler.sample((root,))
            vector = _reembed(sampled, provider, frozen.self_weight)[0]
            hop_events = _events_for_root(sampled, sampled.root_ids[0])
            out.append(RootDelta(position, root, EDGE_CORRECTED, vector, hop_events))
        return out
