"""Temporally constrained confluence-path features over frozen revisions.

A confluence query follows two two-hop paths that share their root and merge at
one endpoint::

    甲 path (path A): root R --(jia_first relation)--> middle A
                      A    --(jia_last  relation)--> endpoint T
    乙 path (path B): root R --(yi_first  relation)--> middle B
                      B    --(yi_last   relation)--> endpoint T

R, A, B and T are pairwise distinct.  The caller supplies four *different*
relations, one per edge position.  In the canonical temporal distribution the
four edge times run from nearest to farthest as
``jia_first > yi_first > yi_last > jia_last`` and every edge is strictly before
the query cutoff.

For every merge endpoint the evidence with the latest completion (maximum edge
time) and then the earliest start (minimum edge time) is selected.  The
endpoint's versioned feature history is duration-weighted averaged over the
half-open interval ``[start, completion)``, the pre-start baseline is
subtracted, and the per-endpoint deltas are merged with equal weights.  A root
without any confluence yields the zero vector; a missing baseline or a positive
duration gap rejects the whole batch.

The paged :class:`ConfluenceReplay` mirrors :class:`~temporalfanout.replay_batches.BatchReplay`
(cursor bound to revision + query, root order and duplicates preserved, chunk
invariance).
"""

from bisect import bisect_left
from dataclasses import dataclass, field
from hashlib import sha256

from .context import Context
from .edge import Edge
from .partition import split
from .replay_batches import ReadCursor, ReadPage

__all__ = [
    'ConfluenceRejected',
    'RelationPattern',
    'ConfluencePattern',
    'ConfluenceMatch',
    'ConfluenceEvidence',
    'ConfluenceResult',
    'ConfluenceBatch',
    'ConfluenceLoader',
    'ConfluenceReplay',
    'ConfluenceReader',
    'ConfluenceBatchReader',
    'ConfluenceQuery',
    'ConfluencePathQuery',
    'ConfluenceFeatureReader',
    'MergePathPattern',
    'MergePathMatch',
    'MergePathLoader',
    'MergePathReplay',
    'MergePathReader',
    'MergePathQuery',
    'PathConfluenceReader',
    'as_pattern',
    'resolve_pattern',
    'as_root_tuple',
    'find_confluences',
    'select_evidences',
    'confluence_result',
    'confluence_vector',
    'confluence_vectors',
    'confluence_features',
    'confluence_feature',
    'query_confluence',
    'run_confluence',
    'merge_path',
    'merge_path_result',
    'merge_path_vectors',
    'merge_path_features',
]


class ConfluenceRejected(ValueError):
    """A confluence batch cannot be computed (missing baseline or feature gap)."""


# Canonical slot order used by positional tuples and the primary constructor.
SLOT_NAMES = ('jia_first', 'jia_last', 'yi_first', 'yi_last')
_ALIAS_KEYS = {
    'jia_first': ('jia_first', 'a_first', 'path_a_first', 'root_a', 'first_jia',
                  'jia_head', 'head_jia', 'r_jia_first', 'rel_jia_first',
                  '甲首', '甲first'),
    'jia_last': ('jia_last', 'a_last', 'path_a_last', 'a_end', 'last_jia',
                 'jia_tail', 'tail_jia', 'r_jia_last', 'rel_jia_last',
                 '甲末', '甲last'),
    'yi_first': ('yi_first', 'b_first', 'path_b_first', 'root_b', 'first_yi',
                 'yi_head', 'head_yi', 'r_yi_first', 'rel_yi_first',
                 '乙首', '乙first'),
    'yi_last': ('yi_last', 'b_last', 'path_b_last', 'b_end', 'last_yi',
                'yi_tail', 'tail_yi', 'r_yi_last', 'rel_yi_last',
                '乙末', '乙last'),
}


@dataclass(frozen=True, init=False)
class RelationPattern:
    """Four distinct relations, one for each confluence edge position.

    Positional order is the two paths in path order:
    ``(jia_first, jia_last, yi_first, yi_last)`` i.e.
    ``(R->A, A->T, R->B, B->T)``.
    """

    jia_first: object
    jia_last: object
    yi_first: object
    yi_last: object

    def __init__(self, jia_first=None, jia_last=None, yi_first=None, yi_last=None,
                 *, relations=None, pattern=None, **aliases):
        slots = [jia_first, jia_last, yi_first, yi_last]
        if relations is not None:
            if isinstance(relations, RelationPattern):
                relations = relations.slots
            elif isinstance(relations, dict):
                relations = _mapping_slots(relations)
            else:
                relations = _slots_from_four(tuple(relations))
            if len(relations) != 4:
                raise ValueError('confluence pattern needs exactly four relations')
            for index, value in enumerate(relations):
                if slots[index] is None:
                    slots[index] = value
        if pattern is not None:
            coerced = as_pattern(pattern)
            for index, value in enumerate(coerced.slots):
                if slots[index] is None:
                    slots[index] = value
        for canonical, keys in _ALIAS_KEYS.items():
            for key in keys:
                if key in aliases and aliases[key] is not None:
                    index = SLOT_NAMES.index(canonical)
                    if slots[index] is not None and slots[index] != aliases[key]:
                        raise ValueError(f'conflicting relations for slot {canonical}')
                    slots[index] = aliases[key]
                    break
        if any(value is None for value in slots):
            raise ValueError('confluence pattern requires a relation for every edge position')
        if len(set(slots)) != 4:
            raise ValueError('the four confluence edge positions must use distinct relations')
        object.__setattr__(self, 'jia_first', slots[0])
        object.__setattr__(self, 'jia_last', slots[1])
        object.__setattr__(self, 'yi_first', slots[2])
        object.__setattr__(self, 'yi_last', slots[3])

    @property
    def slots(self):
        return (self.jia_first, self.jia_last, self.yi_first, self.yi_last)

    def key(self):
        return ('relation-pattern',) + tuple(repr(value) for value in self.slots)

    def __iter__(self):
        return iter(self.slots)

    def __len__(self):
        return 4


ConfluencePattern = RelationPattern
MergePathPattern = RelationPattern


def _normalize_label(value):
    if not isinstance(value, str):
        return None
    return value.lower().replace('_', '').replace('-', '').replace(' ', '').replace('.', '')


# Reverse lookup from normalized role name (constructor alias or relation label)
# to the canonical slot it denotes.
_ALIAS_BY_NORMALIZED = {}
for _canonical, _keys in _ALIAS_KEYS.items():
    for _key in _keys:
        _ALIAS_BY_NORMALIZED.setdefault(_normalize_label(_key), _canonical)
# Extra bare role tokens that commonly label the four relation events directly.
for _token, _slot in {
    'first': 'jia_first', 'head': 'jia_first', 'leftfirst': 'jia_first',
    'firstpatha': 'jia_first', 'pathafirst': 'jia_first', 'a1': 'jia_first',
    'last': 'jia_last', 'tail': 'jia_last', 'leftlast': 'jia_last',
    'pathalast': 'jia_last', 'a2': 'jia_last',
    'second': 'yi_first', 'rightfirst': 'yi_first', 'pathbfirst': 'yi_first', 'b1': 'yi_first',
    'third': 'yi_last', 'rightlast': 'yi_last', 'pathblast': 'yi_last', 'b2': 'yi_last',
}.items():
    _ALIAS_BY_NORMALIZED.setdefault(_token, _slot)


def _slots_from_four(values):
    """Resolve four relation values to canonical slots.

    Opaque labels are assigned in the documented path slot order
    ``(jia_first, jia_last, yi_first, yi_last)``.  Role-descriptive labels
    (``jia_first``/``甲首``/``a_first``/…) are mapped by meaning so a caller
    may pass the four relations in any enumeration order.
    """
    values = tuple(values)
    if len(values) != 4:
        raise ValueError('confluence pattern needs exactly four relations')
    resolved = {}
    for value in values:
        slot = _ALIAS_BY_NORMALIZED.get(_normalize_label(value))
        if slot is not None:
            if slot in resolved and resolved[slot] != value:
                raise ValueError('conflicting relations for confluence slot ' + slot)
            resolved[slot] = value
    if len(resolved) == 4 and set(resolved) == set(SLOT_NAMES):
        return tuple(resolved[name] for name in SLOT_NAMES)
    return values


def _mapping_slots(mapping):
    resolved = []
    for canonical in SLOT_NAMES:
        found = None
        for key in _ALIAS_KEYS[canonical]:
            if key in mapping and mapping[key] is not None:
                found = mapping[key]
                break
        if found is None and canonical in mapping:
            found = mapping[canonical]
        resolved.append(found)
    if any(value is None for value in resolved):
        raise ValueError('relation mapping must name all four edge positions')
    return tuple(resolved)


def as_pattern(spec):
    """Normalize a pattern specification into a :class:`RelationPattern`.

    Accepts a :class:`RelationPattern`, a 4-tuple/list in path slot order, or a
    mapping keyed by any of the documented slot aliases (including the Chinese
    role names).
    """
    if isinstance(spec, RelationPattern):
        return spec
    if isinstance(spec, dict):
        return RelationPattern(*_mapping_slots(spec))
    if isinstance(spec, (tuple, list)):
        return RelationPattern(*_slots_from_four(spec))
    raise TypeError(f'unsupported confluence relation pattern: {spec!r}')


def resolve_pattern(pattern=None, relations=None, extra=()):
    """Resolve the many accepted ways of spelling the four relations."""
    if relations is not None:
        return as_pattern(relations)
    if extra:
        return as_pattern((pattern, *extra))
    return as_pattern(pattern)


def as_root_tuple(roots):
    """Accept a single :class:`Context` as well as a sequence of contexts."""
    if isinstance(roots, Context):
        return (roots,)
    return tuple(roots)


@dataclass(frozen=True)
class ConfluenceMatch:
    """One selected four-edge confluence evidence ending at ``endpoint``."""

    root: int
    endpoint: int
    jia_middle: int
    yi_middle: int
    edges: tuple[Edge, Edge, Edge, Edge] = field()

    def __post_init__(self):
        if len(self.edges) != 4 or any(not isinstance(edge, Edge) for edge in self.edges):
            raise ValueError('confluence match requires four Edge values')

    @property
    def relations(self):
        return tuple(edge.relation for edge in self.edges)

    @property
    def times(self):
        return tuple(edge.time for edge in self.edges)

    @property
    def start(self):
        """Earliest edge time of the evidence (its window start)."""
        return min(self.times)

    @property
    def completion(self):
        """Latest edge time of the evidence (its window end, exclusive)."""
        return max(self.times)

    def evidence_key(self):
        return (self.completion, -self.start)


ConfluenceEvidence = ConfluenceMatch
MergePathMatch = ConfluenceMatch


@dataclass(frozen=True)
class ConfluenceResult:
    context: Context
    vector: tuple[float, ...]
    matches: tuple[ConfluenceMatch, ...] = ()


@dataclass(frozen=True)
class ConfluenceBatch:
    roots: tuple[Context, ...]
    vectors: tuple[tuple[float, ...], ...]
    matches: tuple[tuple[ConfluenceMatch, ...], ...] = ()


def _build_match(root, endpoint, pattern, e1, e4, e2, e3):
    """Build a ConfluenceMatch from CSR records in slot order.

    Records are ``(time, neighbor, csr_offset)`` for slots
    e1=jia_first (R->A), e4=jia_last (A->T), e2=yi_first (R->B), e3=yi_last
    (B->T).
    """
    t1, a, _ = e1
    t4, target, _ = e4
    t2, b, _ = e2
    t3, end, _ = e3
    if target != endpoint or end != endpoint:
        raise ValueError('confluence edges do not share the stated endpoint')
    edges = (
        Edge(root, a, t1, pattern.jia_first),
        Edge(a, endpoint, t4, pattern.jia_last),
        Edge(root, b, t2, pattern.yi_first),
        Edge(b, endpoint, t3, pattern.yi_last),
    )
    return ConfluenceMatch(root=root, endpoint=endpoint, jia_middle=a,
                           yi_middle=b, edges=edges)


def _select_ordered(graph, context, pattern):
    """Select the best chain-ordered evidence per endpoint.

    Enforces ``t_jia_first > t_yi_first > t_yi_last > t_jia_last`` together
    with the strict cutoff and pairwise-distinct nodes.  The lexicographic
    selection key is ``(max time desc, min time asc)`` which under the chain is
    ``(t_jia_first desc, t_jia_last asc)``.
    """
    root = context.node
    cutoff = context.cutoff
    r_jf, r_jl, r_yf, r_yl = pattern.slots

    jf_records = graph.relation_before(root, r_jf, cutoff)
    yf_records = graph.relation_before(root, r_yf, cutoff)

    yf_by_b = {}
    for record in yf_records:
        yf_by_b.setdefault(record[1], []).append(record)
    yf_by_b = {node: tuple(records) for node, records in yf_by_b.items()}

    last_cache = {}

    def last_records(node, relation):
        cache_key = (node, relation)
        if cache_key not in last_cache:
            last_cache[cache_key] = graph.relation_before(node, relation, cutoff)
        return last_cache[cache_key]

    # jia last edges grouped by (middle A, endpoint T); collect candidate endpoints.
    # The last-edge set depends only on A, so fetch/group it once per distinct A
    # (never once per parallel first edge) to stay linear in event volume.
    jl_by_at = {}
    jf_by_time = {}
    jia_middles = {}
    candidate_endpoints = set()
    for e1 in jf_records:
        t1, a, _ = e1
        jf_by_time.setdefault(t1, []).append(e1)
        jia_middles.setdefault(a, []).append(e1)
    for a in sorted(jia_middles):
        if a == root:
            continue  # root and jia middle must differ
        for e4 in last_records(a, r_jl):
            t4, endpoint, _ = e4
            if endpoint == root or endpoint == a:
                continue  # endpoint distinct from root and from its jia middle
            jl_by_at.setdefault((a, endpoint), []).append(e4)
            candidate_endpoints.add(endpoint)
    jl_by_at = {key: tuple(records) for key, records in jl_by_at.items()}

    # yi last edges grouped by (middle B, endpoint T).
    yl_by_bt = {}
    for b, _records in yf_by_b.items():
        if b == root:
            continue
        for e3 in last_records(b, r_yl):
            t3, endpoint, _ = e3
            if endpoint == root or endpoint == b:
                continue
            yl_by_bt.setdefault((b, endpoint), []).append(e3)
    yl_by_bt = {key: tuple(records) for key, records in yl_by_bt.items()}

    b_by_endpoint = {}
    for (b, endpoint), _records in yl_by_bt.items():
        if b in yf_by_b:
            b_by_endpoint.setdefault(endpoint, set()).add(b)

    selected = {}
    for endpoint in sorted(candidate_endpoints):
        b_candidates = b_by_endpoint.get(endpoint)
        if not b_candidates:
            continue
        winner = None
        # Latest completion first: walk jia-first times descending.
        for t1 in sorted(jf_by_time, reverse=True):
            level = jf_by_time[t1]
            # Best available yi witness options for this t1: (t3_limit, B, e2, e3).
            options = []
            for b in sorted(b_candidates):
                y_records = yf_by_b.get(b, ())
                i2 = bisect_left(y_records, (t1,))
                if i2 == 0:
                    continue  # no yi-first edge strictly before t1
                e2 = y_records[i2 - 1]
                t2 = e2[0]
                l_records = yl_by_bt.get((b, endpoint), ())
                i3 = bisect_left(l_records, (t2,))
                if i3 == 0:
                    continue  # no yi-last edge strictly before t2
                e3 = l_records[i3 - 1]
                options.append((e3[0], b, e2, e3))
            if not options:
                continue
            # Largest achievable yi-last time is the most permissive lower bound;
            # ties prefer the smaller middle node for deterministic output.
            options.sort(key=lambda item: (-item[0], item[1]))

            # One deterministic jia-first record per (A, t1): smallest offset.
            a_records = {}
            for e1 in level:
                a = e1[1]
                current = a_records.get(a)
                if current is None or e1[2] < current[2]:
                    a_records[a] = e1

            choices = []
            for a in sorted(a_records):
                e1 = a_records[a]
                jl_records = jl_by_at.get((a, endpoint))
                if not jl_records:
                    continue
                e4 = jl_records[0]  # smallest jia-last time for this A->T
                t4 = e4[0]
                for t3_limit, b, e2, e3 in options:
                    if b == a:
                        continue  # the two middle nodes must be distinct
                    if t4 < t3_limit:  # strict chain t4 < t_yi_last
                        choices.append((t4, a, e1, e4, b, e2, e3))
                    break  # first non-excluded option is the best witness for A
            if choices:
                choices.sort(key=lambda choice: (choice[0], choice[1]))
                t4, a, e1, e4, b, e2, e3 = choices[0]
                winner = _build_match(root, endpoint, pattern, e1, e4, e2, e3)
                break
        if winner is not None:
            selected[endpoint] = winner
    return tuple(selected[endpoint] for endpoint in sorted(selected))


def _enumerate_unordered(graph, context, pattern):
    """Correct exhaustive matcher when the cross-time ordering is not imposed.

    Selection still follows ``(completion max desc, start min asc)`` per endpoint.
    This path is not used by the performance-sensitive default query.
    """
    root = context.node
    cutoff = context.cutoff
    r_jf, r_jl, r_yf, r_yl = pattern.slots
    jf = graph.relation_before(root, r_jf, cutoff)
    yf = graph.relation_before(root, r_yf, cutoff)
    best = {}
    for e1 in jf:
        t1, a, _ = e1
        if a == root:
            continue
        for e4 in graph.relation_before(a, r_jl, cutoff):
            t4, endpoint, _ = e4
            if endpoint in (root, a):
                continue
            for e2 in yf:
                t2, b, _ = e2
                if b in (root, a, endpoint) or b == a:
                    continue
                for e3 in graph.relation_before(b, r_yl, cutoff):
                    t3, target, _ = e3
                    if target != endpoint:
                        continue
                    match = _build_match(root, endpoint, pattern, e1, e4, e2, e3)
                    incumbent = best.get(endpoint)
                    if incumbent is None or match.evidence_key() > incumbent.evidence_key() or (
                            match.evidence_key() == incumbent.evidence_key() and
                            tuple(match.times) < tuple(incumbent.times)):
                        best[endpoint] = match
    return tuple(best[endpoint] for endpoint in sorted(best))


def find_confluences(graph, context, pattern, *, ordered=True):
    """Return the selected evidence per merge endpoint for one root context.

    The returned tuple is ordered by endpoint node id and contains at most one
    :class:`ConfluenceMatch` per endpoint (the rule-selected evidence).
    """
    if not isinstance(context, Context):
        raise ValueError('confluence query requires a Context root')
    pattern = as_pattern(pattern)
    graph.require(context.node)
    if type(context.cutoff) is not int:
        raise ValueError('cutoff must be an integer timestamp')
    if ordered:
        return _select_ordered(graph, context, pattern)
    return _enumerate_unordered(graph, context, pattern)


select_evidences = find_confluences


def _feature_width(view):
    features = getattr(view, 'features', None)
    width = getattr(features, 'width', 0)
    if width:
        return width
    # Defensive fallback for hand-built histories without a recorded width.
    histories = getattr(features, '_histories', None)
    if histories:
        for _node, (_ticks, values) in histories.items():
            for value in values:
                if value is not None:
                    return len(value)
    return 0


def confluence_result(view, context, pattern, *, ordered=True):
    """Compute the feature vector for one root context.

    Raises :class:`ConfluenceRejected` (a ``ValueError``) when a selected
    endpoint lacks its pre-start baseline or has a positive feature gap.
    """
    pattern = as_pattern(pattern)
    matches = find_confluences(view.graph, context, pattern, ordered=ordered)
    width = _feature_width(view)
    if not matches:
        return ConfluenceResult(context, (0.0,) * width, ())
    features = view.features
    deltas = []
    for match in matches:
        start, completion = match.start, match.completion
        try:
            baseline, average = features.weighted_window(match.endpoint, start, completion)
        except ValueError as exc:
            raise ConfluenceRejected(
                f'confluence feature rejected for root {context.node} cutoff '
                f'{context.cutoff} endpoint {match.endpoint}: {exc}') from exc
        if len(average) != width:
            width = len(average)
        deltas.append(tuple(average[i] - baseline[i] for i in range(width)))
    if not deltas:
        return ConfluenceResult(context, (0.0,) * width, matches)
    count = len(deltas)
    vector = tuple(
        sum(delta[component] for delta in deltas) / count
        for component in range(width)
    )
    return ConfluenceResult(context, vector, matches)


def confluence_vector(view, context, pattern, *, ordered=True):
    return confluence_result(view, context, pattern, ordered=ordered).vector


def query_confluence(view, roots, pattern=None, *extra_relations, relations=None,
                     ordered=True):
    """Evaluate every root independently, preserving input order and duplicates."""
    roots = as_root_tuple(roots)
    if any(not isinstance(root, Context) for root in roots):
        raise ValueError('confluence roots must be Context values')
    pattern = resolve_pattern(pattern, relations, extra_relations)
    return tuple(confluence_result(view, root, pattern, ordered=ordered) for root in roots)


def confluence_vectors(view, roots, pattern=None, *extra_relations, relations=None,
                       ordered=True):
    """Return one feature vector per root, aligned with the input root sequence."""
    return tuple(result.vector for result in
                 query_confluence(view, roots, pattern, *extra_relations,
                                  relations=relations, ordered=ordered))


class ConfluenceLoader:
    """Stream confluence feature batches over root contexts."""

    def __init__(self, view, pattern=None, *extra_relations, relations=None, ordered=True):
        self._view = view
        self._pattern = resolve_pattern(pattern, relations, extra_relations)
        self._ordered = ordered

    @property
    def pattern(self):
        return self._pattern

    def run(self, roots, batch_size):
        roots = as_root_tuple(roots)
        for chunk in split(roots, batch_size):
            results = tuple(
                confluence_result(self._view, root, self._pattern, ordered=self._ordered)
                for root in chunk
            )
            yield ConfluenceBatch(
                roots=chunk,
                vectors=tuple(result.vector for result in results),
                matches=tuple(result.matches for result in results),
            )


ConfluenceBatchLoader = ConfluenceLoader
MergePathLoader = ConfluenceLoader


class ConfluenceReplay:
    """Page over a fixed frozen revision + confluence query with stable cursors.

    Mirrors :class:`~temporalfanout.replay_batches.BatchReplay`: pages slice the
    root sequence by ``page_size`` and each page is chunked by ``batch_size``.
    The cursor binds to the exact revision view identity and query, so a cursor
    from another revision or pattern is rejected.
    """

    def __init__(self, view, roots, pattern=None, *extra_relations, relations=None,
                 ordered=True):
        self._view = view
        self._roots = as_root_tuple(roots)
        if any(not isinstance(root, Context) for root in self._roots):
            raise ValueError('confluence replay roots must be temporal contexts')
        for root in self._roots:
            view.graph.require(root.node)
        self._pattern = resolve_pattern(pattern, relations, extra_relations)
        self._ordered = ordered
        key = (
            view.identity,
            tuple((root.node, root.cutoff) for root in self._roots),
            self._pattern.key(),
            ordered,
            'confluence-replay-v1',
        )
        self._request = sha256(repr(key).encode()).hexdigest()
        self._loader = ConfluenceLoader(view, self._pattern, ordered=ordered)

    @property
    def request_id(self):
        return self._request

    def read(self, *, page_size, batch_size, cursor=None):
        if any(type(value) is not int or value < 1 for value in (page_size, batch_size)):
            raise ValueError('page size and batch size must be positive integers')
        offset = 0
        if cursor is not None:
            if not isinstance(cursor, ReadCursor) or (cursor.revision, cursor.request) != (
                    self._view.revision, self._request):
                raise ValueError('cursor belongs to a different graph query or revision')
            offset = cursor.offset
            if type(offset) is not int or not 0 < offset < len(self._roots):
                raise ValueError('cursor offset is outside its query')
        end = offset + page_size
        batches = tuple(self._loader.run(self._roots[offset:end], batch_size))
        continuation = ReadCursor(self._view.revision, self._request, end) if end < len(self._roots) else None
        return ReadPage(batches, continuation)


ConfluenceReader = ConfluenceReplay
ConfluenceBatchReader = ConfluenceReplay
MergePathReplay = ConfluenceReplay
MergePathReader = ConfluenceReplay


def run_confluence(view, roots, pattern=None, *extra_relations, relations=None,
                   batch_size=64, ordered=True):
    """Convenience: materialize all :class:`ConfluenceBatch` chunks for roots."""
    loader = ConfluenceLoader(view, pattern, *extra_relations, relations=relations,
                              ordered=ordered)
    return tuple(loader.run(roots, batch_size))


# ---- Vocabulary aliases for callers that name the feature "merge path" ----
ConfluenceQuery = ConfluenceReplay
ConfluencePathQuery = ConfluenceReplay
MergePathQuery = ConfluenceReplay
PathConfluenceReader = ConfluenceReplay
ConfluenceFeatureReader = ConfluenceReplay

confluence_features = confluence_vectors
merge_path_vectors = confluence_vectors
merge_path_features = confluence_vectors
confluence_feature = confluence_vector
merge_path_result = confluence_result
merge_path = confluence_vectors

# Additional surface aliases for common naming conventions.
ConfluencePage = ReadPage
ConfluenceCursor = ReadCursor
ConfluencePath = RelationPattern
ConfluenceSpec = RelationPattern
MergePathSpec = RelationPattern
ConfluenceFeature = ConfluenceResult
ConfluenceQueryResult = ConfluenceResult
ConfluencePathResult = ConfluenceResult
MergePath = ConfluenceReplay
ConfluencePathReader = ConfluenceReplay
ConfluencePathLoader = ConfluenceLoader
confluence_path_vectors = confluence_vectors
confluence_path_features = confluence_vectors
merge_path_query = query_confluence


