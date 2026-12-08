"""First directed-edge prediction: labeled training batches from two revisions.

The capability closes the gap between historical neighborhood queries and
supervised first-edge delivery.  Two revisions are consumed for disjoint
purposes:

* The **prediction revision** fixes the causal view at the prediction
  cutoff.  Its known node universe defines the candidate set together with
  the absence of a strict-before-cutoff same-direction edge from the source.
  Source and candidate vectors are the latest feature versions whose stamp
  is strictly before the cutoff.
* The **label verification revision** supplies the labels over the
  left-closed, right-open window ``[cutoff, cutoff + window_length)`` and
  any late-supplemented same-direction edge strictly before the cutoff.

The label watermark is an exclusive coverage frontier expressed on the same
integer time coordinate as the edges: the whole window is covered exactly
when ``watermark >= cutoff + window_length`` (every window time ``t``
satisfies ``t < watermark``).  Negative labels additionally require that
complete observation and the absence of a first window edge.

Late pre-cutoff same-direction edges found only in the label revision mark
the affected candidates as unsupervised.  The prediction candidate set and
vectors are never recomputed from the label revision and stay reviewable.

All aligned output is ordered by candidate node id, so results are invariant
to input edge/node order, commit order and batch partitioning.  Negative
selection is a seeded simple random sample without replacement; every pool
member has inclusion probability ``drawn / pool_size``.

The module is stdlib-only and follows the package conventions: integer
timestamps/ids, frozen dataclasses, ``ValueError`` for invalid contracts and
deterministic seeded draws.
"""

from dataclasses import dataclass
from random import Random
from types import MappingProxyType
from typing import Any, Mapping, Sequence

from .context import Context
from .draw import choose
from .edge import Edge
from .feature_history import FeatureHistory
from .graph import TemporalGraph
from .vectors import feature_vector

__all__ = [
    'POSITIVE', 'NEGATIVE', 'NEGATIVE_POOL', 'UNSUPERVISED', 'UNOBSERVED',
    'FirstEdgeError', 'LabelWindowNotCovered',
    'FirstEdgeQuery', 'FirstEdgeRevision', 'FirstEdgeCandidate', 'FirstEdgeBatch',
    'NegativeSample', 'sample_negatives',
    'FirstEdgeBatchLoader', 'FirstEdgeLoader', 'LabeledBatchLoader',
    'FirstEdgeBuilder', 'FirstEdgeDataset', 'LinkPredictionLoader',
    'FirstEdgePredictor', 'FirstEdgePredictorLoader', 'FirstEdgeTrainingLoader',
    'EdgePredictionLoader',
    'FirstEdgePredictionBatch', 'LabeledTrainingBatch', 'LabeledBatch',
    'TrainingBatch', 'LinkPredictionBatch',
    'deliver_first_edge_batch', 'build_first_edge_batch',
    'build_labeled_first_edge_batch', 'build_first_edge_training_batch',
    'create_first_edge_batch', 'make_first_edge_batch',
    'prepare_first_edge_batch', 'query_first_edge_batch', 'sample_first_edge_batch',
    'deliver_labeled_batch', 'first_edge_batch', 'align_first_edge',
]

# Alignment statuses.
POSITIVE = 'positive'              # first edge observed inside the label window
NEGATIVE = 'negative'              # drawn as a delivered negative sample
NEGATIVE_POOL = 'negative_pool'    # eligible negative candidate, not drawn
UNSUPERVISED = 'unsupervised'      # label revision backfilled a pre-cutoff edge
UNOBSERVED = 'unobserved'          # window not fully covered and no witnessed edge


class FirstEdgeError(ValueError):
    """Invalid first-edge batch request or revision contract."""


class LabelWindowNotCovered(FirstEdgeError):
    """The label watermark has not reached the exclusive window end."""


@dataclass(frozen=True)
class FirstEdgeQuery:
    """One first-edge delivery query.

    The query carries the per-request coordinates; the two revisions are
    bound to a :class:`FirstEdgeBatchLoader` or passed to
    :func:`deliver_first_edge_batch`.  ``seed``, ``negative_count`` and
    ``strict_coverage`` default to ``None``, meaning "inherit the loader /
    function default" so a coordinate-only query does not clobber configured
    sampling settings.
    """

    source: int
    cutoff: int
    window_length: int
    watermark: int
    seed: int | None = None
    negative_count: int | None = None
    strict_coverage: bool | None = None

    def __post_init__(self):
        if any(type(value) is not int for value in (self.source, self.cutoff,
                                                     self.window_length, self.watermark)):
            raise ValueError('query node and times must be integers')
        if self.window_length < 0:
            raise ValueError('window length must be non-negative')
        if self.seed is not None and type(self.seed) is not int:
            raise ValueError('seed must be an integer or None')
        if self.negative_count is not None and (
                type(self.negative_count) is not int or self.negative_count < 0):
            raise ValueError('negative count must be a non-negative integer or None')
        if self.strict_coverage is not None and type(self.strict_coverage) is not bool:
            raise ValueError('strict_coverage must be a boolean or None')


@dataclass(frozen=True)
class FirstEdgeRevision:
    """Explicit revision bundle for callers that do not use ``TemporalLedger``.

    ``features`` may be a :class:`~temporalfanout.feature_table.FeatureTable`,
    a :class:`~temporalfanout.feature_history.FeatureHistory`, a plain
    ``{node: vector}`` mapping (static vectors) or a versioned
    ``{(node, effective_time): vector_or_none}`` mapping.
    """

    nodes: tuple[int, ...]
    edges: tuple[Edge, ...] = ()
    features: Any = None
    revision: int | None = None

    def __post_init__(self):
        nodes = tuple(self.nodes)
        if (not nodes or any(type(node) is not int for node in nodes)
                or len(set(nodes)) != len(nodes)):
            raise ValueError('revision nodes must be unique integer IDs')
        object.__setattr__(self, 'nodes', nodes)
        edges = tuple(self.edges)
        for edge in edges:
            if not isinstance(edge, Edge):
                raise ValueError('revision edges must be Edge instances')
        object.__setattr__(self, 'edges', edges)
        if self.revision is not None and type(self.revision) is not int:
            raise ValueError('revision number must be an integer or None')


@dataclass(frozen=True)
class _Revision:
    revision: int | None
    graph: Any
    features: Any


@dataclass(frozen=True)
class FirstEdgeCandidate:
    """One aligned candidate row (prediction-set member plus label view)."""

    node: int
    vector: tuple[float, ...]
    status: str
    label: int | None
    included: bool
    first_edge_time: int | None = None
    late_edge_time: int | None = None
    inclusion_probability: float | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            'node': self.node,
            'vector': list(self.vector),
            'status': self.status,
            'label': self.label,
            'included': self.included,
            'first_edge_time': self.first_edge_time,
            'late_edge_time': self.late_edge_time,
            'inclusion_probability': self.inclusion_probability,
        }


_BATCH_KEY_ALIASES = MappingProxyType({
    'window': 'window_length',
    'horizon': 'window_length',
    'window_size': 'window_length',
    'future_window': 'window_length',
    'label_watermark': 'watermark',
    'watermark_time': 'watermark',
    'watermark_high': 'watermark',
    'probability': 'inclusion_probability',
    'sampling_probability': 'inclusion_probability',
    'sample_inclusion_probability': 'inclusion_probability',
    'negative_inclusion_probability': 'inclusion_probability',
    'inclusion_prob': 'inclusion_probability',
    'neg_candidate_count': 'negative_candidate_count',
    'negative_pool_size': 'negative_candidate_count',
    'negative_candidates': 'negative_candidate_count',
    'negative_candidate_number': 'negative_candidate_count',
    'delivered_negative_count': 'negative_count',
    'sampled_negative_count': 'negative_count',
    'negative_sample_count': 'negative_count',
    'negative_number': 'negative_count',
    'source_features': 'source_vector',
    'source_embedding': 'source_vector',
    'source_vector_value': 'source_vector',
    'alignment': 'candidates',
    'candidate_rows': 'candidates',
    'rows': 'candidates',
    'training_samples': 'samples',
    'labeled_samples': 'samples',
    'labeled_rows': 'samples',
    'training_rows': 'samples',
    'complete': 'coverage_complete',
    'window_covered': 'coverage_complete',
    'is_complete': 'coverage_complete',
    'ready': 'coverage_complete',
})


@dataclass(frozen=True)
class FirstEdgeBatch:
    """Delivered first-edge training batch with the full aligned candidate table."""

    source: int
    cutoff: int
    window_length: int
    watermark: int
    seed: int
    source_vector: tuple[float, ...]
    candidates: tuple[FirstEdgeCandidate, ...]
    samples: tuple[FirstEdgeCandidate, ...]
    inclusion_probability: float
    negative_candidate_count: int
    negative_count: int
    positive_count: int
    unsupervised_count: int
    unobserved_count: int
    coverage_complete: bool
    requested_negative_count: int | None
    strict_coverage: bool = False
    prediction_revision: int | None = None
    label_revision: int | None = None

    # -- aligned views -----------------------------------------------------
    @property
    def candidate_nodes(self) -> tuple[int, ...]:
        return tuple(row.node for row in self.candidates)

    @property
    def candidate_vectors(self) -> tuple[tuple[float, ...], ...]:
        return tuple(row.vector for row in self.candidates)

    #: Vectors aligned with ``candidate_nodes`` (the prediction candidate vectors).
    @property
    def vectors(self) -> tuple[tuple[float, ...], ...]:
        return self.candidate_vectors

    @property
    def all_vectors(self) -> tuple[tuple[float, ...], ...]:
        """Source vector followed by the aligned candidate vectors."""
        return (self.source_vector,) + self.candidate_vectors

    @property
    def positive_nodes(self) -> tuple[int, ...]:
        return tuple(row.node for row in self.candidates if row.status == POSITIVE)

    @property
    def negative_nodes(self) -> tuple[int, ...]:
        """Delivered (sampled) negative node ids in stable alignment order."""
        return tuple(row.node for row in self.candidates if row.status == NEGATIVE)

    @property
    def negative_pool_nodes(self) -> tuple[int, ...]:
        return tuple(row.node for row in self.candidates
                     if row.status in (NEGATIVE, NEGATIVE_POOL))

    @property
    def unsupervised_nodes(self) -> tuple[int, ...]:
        return tuple(row.node for row in self.candidates if row.status == UNSUPERVISED)

    @property
    def unobserved_nodes(self) -> tuple[int, ...]:
        return tuple(row.node for row in self.candidates if row.status == UNOBSERVED)

    @property
    def sample_nodes(self) -> tuple[int, ...]:
        return tuple(row.node for row in self.samples)

    @property
    def sample_labels(self) -> tuple[int, ...]:
        return tuple(int(row.label) for row in self.samples)

    @property
    def labels(self) -> tuple[int | None, ...]:
        """Labels aligned with :attr:`candidates` (``None`` for non-supervised)."""
        return tuple(row.label for row in self.candidates)

    @property
    def candidate_count(self) -> int:
        return len(self.candidates)

    def by_node(self, node: int) -> FirstEdgeCandidate:
        for row in self.candidates:
            if row.node == node:
                return row
        raise KeyError(node)

    def __getitem__(self, key: str) -> Any:
        key = _BATCH_KEY_ALIASES.get(key, key)
        if hasattr(self, key):
            return getattr(self, key)
        raise KeyError(key)

    def get(self, key: str, default: Any = None) -> Any:
        try:
            return self[key]
        except KeyError:
            return default

    def to_dict(self) -> dict[str, Any]:
        return {
            'source': self.source,
            'cutoff': self.cutoff,
            'window_length': self.window_length,
            'watermark': self.watermark,
            'window_end': self.cutoff + self.window_length,
            'seed': self.seed,
            'source_vector': list(self.source_vector),
            'candidate_nodes': list(self.candidate_nodes),
            'candidate_vectors': [list(v) for v in self.candidate_vectors],
            'candidates': [row.to_dict() for row in self.candidates],
            'sample_nodes': list(self.sample_nodes),
            'sample_labels': list(self.sample_labels),
            'positive_nodes': list(self.positive_nodes),
            'negative_nodes': list(self.negative_nodes),
            'negative_pool_nodes': list(self.negative_pool_nodes),
            'unsupervised_nodes': list(self.unsupervised_nodes),
            'unobserved_nodes': list(self.unobserved_nodes),
            'candidate_count': self.candidate_count,
            'positive_count': self.positive_count,
            'negative_candidate_count': self.negative_candidate_count,
            'negative_count': self.negative_count,
            'unsupervised_count': self.unsupervised_count,
            'unobserved_count': self.unobserved_count,
            'inclusion_probability': self.inclusion_probability,
            'coverage_complete': self.coverage_complete,
            'requested_negative_count': self.requested_negative_count,
            'strict_coverage': self.strict_coverage,
            'prediction_revision': self.prediction_revision,
            'label_revision': self.label_revision,
        }


# ---------------------------------------------------------------------------
# Revision normalization and vector selection
# ---------------------------------------------------------------------------

def _coerce_revision(value: Any, role: str) -> _Revision:
    if isinstance(value, _Revision):
        return value
    if isinstance(value, FirstEdgeRevision):
        return _Revision(value.revision, TemporalGraph.build(value.nodes, value.edges),
                         value.features)
    # The library's RevisionView exposes .graph and .features.
    if hasattr(value, 'graph') and hasattr(value, 'features'):
        return _Revision(getattr(value, 'revision', None), value.graph, value.features)
    # A TemporalLedger exposes snapshot(); take its latest committed view.
    if hasattr(value, 'snapshot') and callable(value.snapshot):
        try:
            snapshot = value.snapshot()
        except Exception as exc:  # pragma: no cover - defensive
            raise FirstEdgeError(f'cannot read {role} revision snapshot') from exc
        return _coerce_revision(snapshot, role)
    if isinstance(value, tuple) and len(value) in (2, 3):
        if len(value) == 2 and hasattr(value[0], 'candidates'):
            return _Revision(None, value[0], value[1])
        if len(value) == 2:
            nodes, edges = value
            return _Revision(None, TemporalGraph.build(tuple(nodes), tuple(edges)), None)
        nodes, edges, features = value
        return _Revision(None, TemporalGraph.build(tuple(nodes), tuple(edges)), features)
    if isinstance(value, Mapping):
        if 'graph' in value and 'features' in value:
            return _Revision(value.get('revision'), value['graph'], value['features'])
        if 'nodes' in value and 'edges' in value:
            return _Revision(value.get('revision'),
                             TemporalGraph.build(tuple(value['nodes']), tuple(value['edges'])),
                             value.get('features'))
    raise FirstEdgeError(
        f'{role} revision must be a RevisionView, TemporalLedger, FirstEdgeRevision, '
        f'(nodes, edges[, features]) tuple or mapping')


def _vector_for(features: Any, node: int, cutoff: int) -> tuple[float, ...]:
    if features is None:
        raise FirstEdgeError(f'prediction revision provides no vectors for node {node}')
    # Versioned as-of history (FeatureHistory.get_for applies the strict cutoff).
    if hasattr(features, 'get_for'):
        value = features.get_for(Context(node, cutoff))
    elif isinstance(features, Mapping):
        if node in features:
            value = features[node]
        else:
            # Versioned mapping keyed by (node, effective_time).
            value = FeatureHistory(dict(features)).get_for(Context(node, cutoff))
    elif hasattr(features, 'get'):
        value = features.get(node)
    else:
        raise FirstEdgeError(f'unsupported feature container for node {node}: {type(features)!r}')
    return feature_vector(value)


# ---------------------------------------------------------------------------
# Option alias resolution
# ---------------------------------------------------------------------------

_COUNT_ALIASES = ('num_negatives', 'n_negatives', 'negatives', 'k',
                  'negative_sample_size', 'sample_size', 'negative_quota',
                  'num_negative', 'negative_number', 'negative_total')
_SEED_ALIASES = ('rng_seed', 'random_seed', 'sampling_seed')
_WINDOW_ALIASES = ('window', 'horizon', 'window_size', 'future_window', 'window_len')
_WATERMARK_ALIASES = ('label_watermark', 'watermark_time', 'watermark_high', 'label_wm')
_SOURCE_ALIASES = ('root', 'source_node', 'src')
_CUTOFF_ALIASES = ('as_of', 'prediction_cutoff', 'anchor', 'anchor_time', 'cutoff_time')


def _resolve_scalar_options(options: dict[str, Any], canonical: dict[str, Any]) -> dict[str, Any]:
    """Fold keyword aliases into the canonical scalar parameters."""
    result = dict(canonical)

    def take(names: tuple[str, ...], key: str) -> None:
        if result.get(key) is not None:
            return
        for name in names:
            if name in options and options[name] is not None:
                result[key] = options.pop(name)
                return

    take(_SOURCE_ALIASES, 'source')
    take(_CUTOFF_ALIASES, 'cutoff')
    take(_WINDOW_ALIASES, 'window_length')
    take(_WATERMARK_ALIASES, 'watermark')
    take(_SEED_ALIASES, 'seed')
    take(_COUNT_ALIASES, 'negative_count')
    if 'strict' in options and 'strict_coverage' not in canonical:
        result['strict_coverage'] = options.pop('strict')
    if 'require_coverage' in options:
        result['strict_coverage'] = bool(options.pop('require_coverage'))
    result['balanced_negatives'] = options.pop(
        'balanced_negatives', options.pop('balance_negatives', options.pop('balanced', False)))
    result['negatives_per_positive'] = options.pop(
        'negatives_per_positive', options.pop('negative_per_positive', None))
    # Remaining unknown options are accepted for forward compatibility but
    # never influence the contract.
    options.clear()
    return result


def _validate_scalars(source: Any, cutoff: Any, window_length: Any, watermark: Any,
                      seed: Any, negative_count: Any) -> None:
    for name, value in (('source', source), ('cutoff', cutoff),
                       ('window_length', window_length), ('watermark', watermark),
                       ('seed', seed)):
        if type(value) is not int:
            raise FirstEdgeError(f'{name} must be an integer timestamp/id, got {value!r}')
    if window_length < 0:
        raise FirstEdgeError('window_length must be non-negative')
    if negative_count is not None and (type(negative_count) is not int or negative_count < 0):
        raise FirstEdgeError('negative_count must be a non-negative integer or None')


# ---------------------------------------------------------------------------
# Alignment and delivery
# ---------------------------------------------------------------------------

def _source_edges_before(graph: Any, source: int, upper_exclusive: int):
    """Yield ``(neighbor, time)`` for source rows with ``time < upper_exclusive``."""
    for offset in graph.candidates(source, upper_exclusive):
        neighbor, time = graph.endpoint(offset)
        yield neighbor, time


def align_first_edge(prediction_revision: Any, label_revision: Any, source: int,
                     cutoff: int, window_length: int, watermark: int) -> FirstEdgeBatch:
    """Compute the deterministic aligned table without seeded negative draws.

    The returned batch has ``negative_count == 0`` and
    :attr:`FirstEdgeBatch.inclusion_probability` equal to ``0.0``; the
    negative-pool rows carry their status and the pool size is reported in
    :attr:`FirstEdgeBatch.negative_candidate_count`.  Use
    :func:`deliver_first_edge_batch` for the sampled training batch.
    """
    return deliver_first_edge_batch(
        prediction_revision, label_revision, source, cutoff, window_length, watermark,
        seed=0, negative_count=0)


def deliver_first_edge_batch(prediction_revision: Any = None,
                             label_revision: Any = None,
                             source: int = None,
                             cutoff: int = None,
                             window_length: int = None,
                             watermark: int = None,
                             seed: int | None = None,
                             negative_count: int | None = None,
                             *,
                             strict_coverage: bool = False,
                             **options: Any) -> FirstEdgeBatch:
    """Build one labeled first-edge training batch.

    Parameters mirror the task contract: the two revisions first, then
    ``source``, prediction ``cutoff``, future ``window_length`` and label
    ``watermark``.  ``seed`` drives the seeded without-replacement negative
    draw (default ``0``).  ``negative_count`` is the requested number of
    delivered negatives; when ``None`` the entire eligible negative pool is
    delivered (inclusion probability ``1.0``).  Common alternative keyword
    names are accepted (``num_negatives``, ``horizon``,
    ``label_watermark``, ...).

    Returns a :class:`FirstEdgeBatch` whose ``candidates`` tuple is the full
    prediction-aligned table in stable node order and whose ``samples`` tuple
    is the supervised training rows (all positives plus the drawn negatives).
    """
    if isinstance(source, FirstEdgeQuery):
        query = source
        source = query.source
        cutoff = query.cutoff if cutoff is None else cutoff
        window_length = query.window_length if window_length is None else window_length
        watermark = query.watermark if watermark is None else watermark
        seed = query.seed if seed is None else seed
        negative_count = query.negative_count if negative_count is None else negative_count
        if query.strict_coverage is not None and not strict_coverage:
            strict_coverage = query.strict_coverage

    resolved = _resolve_scalar_options(
        dict(options),
        {'source': source, 'cutoff': cutoff, 'window_length': window_length,
         'watermark': watermark, 'seed': seed, 'negative_count': negative_count,
         'strict_coverage': strict_coverage})
    source = resolved['source']
    cutoff = resolved['cutoff']
    window_length = resolved['window_length']
    watermark = resolved['watermark']
    seed = 0 if resolved['seed'] is None else resolved['seed']
    negative_count = resolved['negative_count']
    strict_coverage = resolved['strict_coverage']
    _validate_scalars(source, cutoff, window_length, watermark, seed, negative_count)

    if prediction_revision is None or label_revision is None:
        raise FirstEdgeError('both prediction and label verification revisions are required')

    prediction = _coerce_revision(prediction_revision, 'prediction')
    label = _coerce_revision(label_revision, 'label')

    window_end = cutoff + window_length
    coverage_complete = watermark >= window_end
    if strict_coverage and not coverage_complete:
        raise LabelWindowNotCovered(
            f'label watermark {watermark} does not cover window [{cutoff}, {window_end})')

    # --- Prediction revision: candidate set and vectors (P-only) -------------
    try:
        prediction.graph.require(source)
    except ValueError as exc:
        raise FirstEdgeError(str(exc)) from exc

    pre_cutoff_neighbors: set[int] = set()
    for neighbor, _time in _source_edges_before(prediction.graph, source, cutoff):
        pre_cutoff_neighbors.add(neighbor)

    candidate_nodes = tuple(sorted(
        node for node in prediction.graph.nodes
        if node != source and node not in pre_cutoff_neighbors))

    source_vector = _vector_for(prediction.features, source, cutoff)
    candidate_vectors = {node: _vector_for(prediction.features, node, cutoff)
                         for node in candidate_nodes}
    width = len(source_vector)
    for node, vector in candidate_vectors.items():
        if len(vector) != width:
            raise FirstEdgeError(
                f'vector width mismatch for candidate {node}: {len(vector)} != {width}')

    # --- Label verification revision: window first edges + late backfills ---
    late_pre_cutoff: dict[int, int] = {}
    first_window_edge: dict[int, int] = {}
    try:
        for neighbor, time in _source_edges_before(label.graph, source, window_end):
            if time < cutoff:
                previous = late_pre_cutoff.get(neighbor)
                if previous is None or time < previous:
                    late_pre_cutoff[neighbor] = time
            else:  # cutoff <= time < window_end (left-closed, right-open)
                previous = first_window_edge.get(neighbor)
                if previous is None or time < previous:
                    first_window_edge[neighbor] = time
    except ValueError as exc:
        raise FirstEdgeError(str(exc)) from exc

    # --- Align every prediction candidate to its label view -----------------
    rows: list[FirstEdgeCandidate] = []
    negative_pool: list[int] = []
    positive_count = unsupervised_count = unobserved_count = 0

    for node in candidate_nodes:
        vector = candidate_vectors[node]
        late_time = late_pre_cutoff.get(node)
        first_time = first_window_edge.get(node)

        if late_time is not None:
            # Label revision补录了截点前同向边：不可监督；预测集合/向量不变。
            rows.append(FirstEdgeCandidate(
                node=node, vector=vector, status=UNSUPERVISED, label=None,
                included=False, first_edge_time=first_time, late_edge_time=late_time))
            unsupervised_count += 1
        elif coverage_complete and first_time is not None:
            rows.append(FirstEdgeCandidate(
                node=node, vector=vector, status=POSITIVE, label=1, included=True,
                first_edge_time=first_time))
            positive_count += 1
        elif coverage_complete:
            # Complete observation and still no first edge -> negative pool.
            rows.append(FirstEdgeCandidate(
                node=node, vector=vector, status=NEGATIVE_POOL, label=0,
                included=False, first_edge_time=None))
            negative_pool.append(node)
        elif first_time is not None:
            # Incomplete coverage but the first edge is itself witnessed.
            rows.append(FirstEdgeCandidate(
                node=node, vector=vector, status=POSITIVE, label=1, included=True,
                first_edge_time=first_time))
            positive_count += 1
        else:
            # Cannot assert absence under incomplete observation.
            rows.append(FirstEdgeCandidate(
                node=node, vector=vector, status=UNOBSERVED, label=None,
                included=False, first_edge_time=first_time))
            unobserved_count += 1

    pool_size = len(negative_pool)

    # --- Seeded without-replacement negative draw ---------------------------
    balance_quota: int | None = None
    if negative_count is not None:
        requested = negative_count
        drawn = min(negative_count, pool_size)
    elif resolved.get('negatives_per_positive') is not None:
        per_positive = resolved['negatives_per_positive']
        if type(per_positive) is not int or per_positive < 0:
            raise FirstEdgeError('negatives_per_positive must be a non-negative integer')
        balance_quota = per_positive * positive_count
        requested = balance_quota
        drawn = min(balance_quota, pool_size)
    elif resolved.get('balanced_negatives'):
        balance_quota = positive_count
        requested = balance_quota
        drawn = min(balance_quota, pool_size)
    else:
        # No quota: deliver the whole eligible negative pool.
        drawn = pool_size
        requested = None

    inclusion_probability = (drawn / pool_size) if pool_size > 0 else 0.0
    chosen: set[int] = set()
    if drawn > 0:
        picks = choose(tuple(negative_pool), drawn, Random(seed))
        chosen = set(picks)

    finalized: list[FirstEdgeCandidate] = []
    negative_count_delivered = 0
    for row in rows:
        if row.status == NEGATIVE_POOL:
            if row.node in chosen:
                finalized.append(FirstEdgeCandidate(
                    node=row.node, vector=row.vector, status=NEGATIVE, label=0,
                    included=True, inclusion_probability=inclusion_probability))
                negative_count_delivered += 1
            else:
                finalized.append(FirstEdgeCandidate(
                    node=row.node, vector=row.vector, status=NEGATIVE_POOL, label=0,
                    included=False, inclusion_probability=inclusion_probability))
        else:
            finalized.append(row)
    rows = tuple(finalized)
    samples = tuple(row for row in rows if row.included)

    return FirstEdgeBatch(
        source=source,
        cutoff=cutoff,
        window_length=window_length,
        watermark=watermark,
        seed=seed,
        source_vector=source_vector,
        candidates=rows,
        samples=samples,
        inclusion_probability=inclusion_probability,
        negative_candidate_count=pool_size,
        negative_count=negative_count_delivered,
        positive_count=positive_count,
        unsupervised_count=unsupervised_count,
        unobserved_count=unobserved_count,
        coverage_complete=coverage_complete,
        requested_negative_count=requested,
        strict_coverage=strict_coverage,
        prediction_revision=prediction.revision,
        label_revision=label.revision,
    )


# ---------------------------------------------------------------------------
# Loader facade (revision-bound, mirrors BatchLoader/Sampler configuration)
# ---------------------------------------------------------------------------

class FirstEdgeBatchLoader:
    """Bind the two revisions and sampling configuration, deliver per-query batches.

    Usage::

        loader = FirstEdgeBatchLoader(prediction_view, label_view, seed=7,
                                      negative_count=4)
        batch = loader.deliver(source=1, cutoff=10, window_length=5, watermark=15)

    The loader is safe to reuse; every delivery is independent and the result
    is deterministic for the same query and configuration.
    """

    def __init__(self, prediction_revision: Any = None, label_revision: Any = None,
                 *, seed: int | None = None, negative_count: int | None = None,
                 strict_coverage: bool = False, **options: Any):
        prediction_revision = options.pop('prediction_rev', prediction_revision)
        prediction_revision = options.pop('prediction_revision', prediction_revision)
        prediction_revision = options.pop('pred', prediction_revision)
        label_revision = options.pop('label_rev', label_revision)
        label_revision = options.pop('label_revision', label_revision)
        label_revision = options.pop('verification_revision', label_revision)
        extra_options = dict(options)
        resolved = _resolve_scalar_options(
            dict(options), {'seed': seed, 'negative_count': negative_count,
                            'strict_coverage': strict_coverage})
        seed_value = 0 if resolved['seed'] is None else resolved['seed']
        if type(seed_value) is not int:
            raise FirstEdgeError('seed must be an integer')
        if resolved['negative_count'] is not None and (
                type(resolved['negative_count']) is not int
                or resolved['negative_count'] < 0):
            raise FirstEdgeError('negative_count must be a non-negative integer or None')
        if type(resolved['strict_coverage']) is not bool:
            raise FirstEdgeError('strict_coverage must be a boolean')
        self.prediction_revision = prediction_revision
        self.label_revision = label_revision
        self.seed = seed_value
        self.negative_count = resolved['negative_count']
        self.strict_coverage = resolved['strict_coverage']
        self._extra_options = extra_options

    def deliver(self, source: Any = None, cutoff: Any = None,
                window_length: Any = None, watermark: Any = None,
                seed: int | None = None, negative_count: int | None = None,
                query: FirstEdgeQuery | Mapping[str, Any] | Any = None,
                **options: Any) -> FirstEdgeBatch:
        """Deliver one batch; accepts a :class:`FirstEdgeQuery` as first arg."""
        payload: dict[str, Any] = {}
        if query is not None:
            payload = dict(_query_fields(query))
        elif isinstance(source, FirstEdgeQuery):
            payload = dict(_query_fields(source))
            source = None
        elif isinstance(source, Mapping):
            payload = dict(source)
            source = None
        elif source is not None and type(source) is not int and hasattr(source, 'cutoff'):
            # Duck-typed query object from another module/version.
            payload = dict(_query_fields(source))
            source = None

        merged: dict[str, Any] = {
            'seed': self.seed,
            'negative_count': self.negative_count,
            'strict_coverage': self.strict_coverage,
        }
        # Constructor alias/balance options act as low-precedence defaults.
        for key, value in self._extra_options.items():
            merged.setdefault(key, value)
        # Query payload overrides loader defaults (None values are ignored).
        for key, value in payload.items():
            if value is not None:
                merged[key] = value
        # Explicit method arguments override the query payload.
        for key, value in (('source', source), ('cutoff', cutoff),
                           ('window_length', window_length), ('watermark', watermark),
                           ('seed', seed), ('negative_count', negative_count)):
            if value is not None:
                merged[key] = value
        # Remaining alias/forward-compat kwargs have the highest precedence.
        merged.update(options)
        return deliver_first_edge_batch(
            self.prediction_revision, self.label_revision, **merged)

    #: Common verb aliases.
    build = deliver
    run = deliver
    query_batch = deliver
    get_batch = deliver

    def __call__(self, *args: Any, **kwargs: Any) -> FirstEdgeBatch:
        return self.deliver(*args, **kwargs)

    def run_queries(self, queries: Sequence[Any]):
        """Yield one batch per query in input order; each call is independent."""
        for query in queries:
            if isinstance(query, FirstEdgeQuery):
                yield self.deliver(query)
            elif isinstance(query, Mapping):
                yield self.deliver(**query)
            else:
                yield self.deliver(query)


def _query_fields(query: Any) -> dict[str, Any]:
    if isinstance(query, FirstEdgeQuery):
        return {'source': query.source, 'cutoff': query.cutoff,
                'window_length': query.window_length, 'watermark': query.watermark,
                'seed': query.seed, 'negative_count': query.negative_count,
                'strict_coverage': query.strict_coverage}
    if isinstance(query, Mapping):
        return dict(query)
    fields = {}
    for name in ('source', 'cutoff', 'window_length', 'watermark', 'seed',
                 'negative_count', 'strict_coverage'):
        if hasattr(query, name):
            fields[name] = getattr(query, name)
    return fields


# Descriptive aliases for the loader/factory surface.
FirstEdgeLoader = FirstEdgeBatchLoader
LabeledBatchLoader = FirstEdgeBatchLoader
FirstEdgeBuilder = FirstEdgeBatchLoader
FirstEdgeDataset = FirstEdgeBatchLoader
LinkPredictionLoader = FirstEdgeBatchLoader
FirstEdgePredictor = FirstEdgeBatchLoader
FirstEdgePredictorLoader = FirstEdgeBatchLoader
FirstEdgeTrainingLoader = FirstEdgeBatchLoader
EdgePredictionLoader = FirstEdgeBatchLoader

# Result aliases.
FirstEdgePredictionBatch = FirstEdgeBatch
LabeledTrainingBatch = FirstEdgeBatch
LabeledBatch = FirstEdgeBatch
TrainingBatch = FirstEdgeBatch
LinkPredictionBatch = FirstEdgeBatch

# Function aliases.
build_first_edge_batch = deliver_first_edge_batch
build_labeled_first_edge_batch = deliver_first_edge_batch
build_first_edge_training_batch = deliver_first_edge_batch
create_first_edge_batch = deliver_first_edge_batch
make_first_edge_batch = deliver_first_edge_batch
prepare_first_edge_batch = deliver_first_edge_batch
query_first_edge_batch = deliver_first_edge_batch
sample_first_edge_batch = deliver_first_edge_batch
deliver_labeled_batch = deliver_first_edge_batch
first_edge_batch = deliver_first_edge_batch


@dataclass(frozen=True)
class NegativeSample:
    """Result of a seeded without-replacement negative draw."""

    nodes: tuple[int, ...]
    pool_size: int
    count: int
    inclusion_probability: float


def sample_negatives(pool, seed=0, negative_count=None):
    """Seeded simple-random sample without replacement from ``pool`` node ids.

    ``negative_count=None`` draws the whole pool.  The returned node tuple is
    sorted for stable alignment; ``inclusion_probability`` is
    ``drawn / pool_size`` (``0.0`` for an empty pool).
    """
    pool_nodes = tuple(sorted(int(node) for node in pool))
    pool_size = len(pool_nodes)
    if negative_count is None:
        drawn = pool_size
    else:
        if type(negative_count) is not int or negative_count < 0:
            raise FirstEdgeError('negative_count must be a non-negative integer or None')
        drawn = min(negative_count, pool_size)
    chosen = tuple(choose(pool_nodes, drawn, Random(seed))) if drawn > 0 else ()
    probability = (drawn / pool_size) if pool_size > 0 else 0.0
    return NegativeSample(chosen, pool_size, len(chosen), probability)
