"""Trainable age-binned softmax attention aggregation.

The library's original :func:`temporalfanout.embed` aggregates sampled edges
with an equal-weight mean.  This module adds the trainable replacement required
by the temporal attention contract:

* sampling and the per-hop strict cutoff semantics are unchanged -- a
  :class:`~temporalfanout.sampled.SampledGraph` produced by
  :class:`~temporalfanout.sampler.Sampler` is consumed as-is;
* attention weights are normalized inside each parent context (one softmax per
  sampled parent row, so parallel edges are separate entries);
* the logit of edge ``e`` at layer ``l`` is exactly
  ``dot(h_parent, h_child) + bias[l][age_bin(age_e)]``;
* ``age_e = parent_context.cutoff - edge_event_time``; bin boundaries and the
  ownership of boundary values are supplied by the caller via :class:`AgeBins`;
* the existing self mixing is preserved:
  ``out = self_weight * h_parent + (1 - self_weight) * pooled``;
* a row without neighbors returns its parent state unchanged;
* the group loss is the MSE over root occurrences in input order (duplicate
  roots are supervised separately), and reverse-mode gradients are returned
  for every layer's age biases and for every selected physical feature
  version (gradients of one version used by several contexts/microbatches are
  summed).

The implementation depends only on the Python standard library and uses the
same float64 arithmetic as an independent reference.
"""

from bisect import bisect_left, bisect_right
from dataclasses import dataclass, field
from math import exp, fsum
from typing import Any, Sequence

from .context import Context
from .plans import Fanouts
from .sampled import SampledGraph
from .sampler import Sampler

__all__ = [
    'AgeBins',
    'AgeBinScheme',
    'AttentionResult',
    'AttentionTrainer',
    'AttentionAggregator',
    'AttentionModel',
    'TrainableAttention',
    'AttentionLayer',
    'zero_biases',
    'normalize_biases',
    'attention_loss_and_gradients',
    'attention_on_sample',
    'attention_aggregate',
    'attention_group',
    'attention_embed',
    'train_attention',
]


# ---------------------------------------------------------------------------
# Age binning
# ---------------------------------------------------------------------------

class AgeBins:
    """Caller-supplied age bin boundaries and boundary ownership.

    ``boundaries`` is a strictly increasing sequence of integer cut points
    ``(b_1, ..., b_k)``; together they define ``k + 1`` bins:

    * ``boundary='upper'`` (default, left-closed intervals)::

          bin 0: age < b_1
          bin i: b_i <= age < b_{i+1}
          bin k: age >= b_k

      A value exactly on a boundary belongs to the higher-index (upper) bin.

    * ``boundary='lower'`` (right-closed intervals)::

          bin 0: age <= b_1
          bin i: b_i < age <= b_{i+1}
          bin k: age > b_k

      A value exactly on a boundary belongs to the lower-index bin.

    Ages are integers here because both the parent cutoff and the edge event
    time are integers; negative ages are legal input only if the caller's
    boundaries place them in a bin (the sampler never emits a non-causal
    edge).
    """

    __slots__ = ('boundaries', 'boundary')

    def __init__(self, boundaries: Sequence[int], boundary: str = 'upper'):
        edges = tuple(int(value) for value in boundaries)
        if not edges:
            raise ValueError('age bins require at least one boundary')
        if any(left >= right for left, right in zip(edges, edges[1:])):
            raise ValueError('age bin boundaries must be strictly increasing')
        if boundary not in ('upper', 'lower'):
            raise ValueError("boundary ownership must be 'upper' or 'lower'")
        self.boundaries = edges
        self.boundary = boundary

    @property
    def num_bins(self) -> int:
        return len(self.boundaries) + 1

    def bin_of(self, age: int) -> int:
        age = int(age)
        if self.boundary == 'upper':
            return bisect_right(self.boundaries, age)
        return bisect_left(self.boundaries, age)

    def __repr__(self) -> str:  # pragma: no cover - debugging aid
        return f'AgeBins({self.boundaries!r}, boundary={self.boundary!r})'


class AgeBinScheme:
    """Explicit ``age -> bin index`` callable with a known number of bins."""

    def __init__(self, assign, num_bins: int):
        if type(num_bins) is not int or num_bins < 1:
            raise ValueError('num_bins must be a positive integer')
        self._assign = assign
        self.num_bins_value = num_bins

    @property
    def num_bins(self) -> int:
        return self.num_bins_value

    def bin_of(self, age: int) -> int:
        index = int(self._assign(int(age)))
        if not 0 <= index < self.num_bins_value:
            raise ValueError('age bin assignment returned an out-of-range bin')
        return index


def coerce_scheme(age_bins: Any) -> Any:
    """Accept an :class:`AgeBins`, :class:`AgeBinScheme`, a duck-typed scheme
    exposing ``num_bins``/``bin_of``, or raw strictly-increasing boundaries."""
    if isinstance(age_bins, (AgeBins, AgeBinScheme)):
        return age_bins
    if hasattr(age_bins, 'bin_of') and hasattr(age_bins, 'num_bins'):
        return age_bins
    if callable(age_bins):
        raise ValueError('a callable age-bin rule must be wrapped in AgeBinScheme(assign, num_bins)')
    return AgeBins(age_bins)


# ---------------------------------------------------------------------------
# Parameters and result
# ---------------------------------------------------------------------------

def zero_biases(num_layers: int, num_bins: int) -> list[list[float]]:
    if type(num_layers) is not int or num_layers < 1:
        raise ValueError('num_layers must be a positive integer')
    if type(num_bins) is not int or num_bins < 1:
        raise ValueError('num_bins must be a positive integer')
    return [[0.0 for _ in range(num_bins)] for _ in range(num_layers)]


def normalize_biases(biases: Sequence[Sequence[float]], num_layers: int,
                       num_bins: int) -> list[list[float]]:
    if biases is None:
        return zero_biases(num_layers, num_bins)
    layers = [tuple(float(value) for value in layer) for layer in biases]
    if len(layers) != num_layers:
        raise ValueError(f'expected {num_layers} layer bias groups, got {len(layers)}')
    for index, layer in enumerate(layers):
        if len(layer) != num_bins:
            raise ValueError(f'layer {index} has {len(layer)} bias values, expected {num_bins}')
        if any(not _finite(value) for value in layer):
            raise ValueError('age biases must be finite numbers')
    return [list(layer) for layer in layers]


def _finite(value: float) -> bool:
    return value == value and value not in (float('inf'), float('-inf'))


@dataclass(frozen=True)
class AttentionResult:
    """Forward vectors, MSE loss and all requested gradients.

    Attributes:
        vectors: Root output vectors in root-occurrence (input) order.  Duplicate
            root occurrences share the same vector but keep separate supervision.
        loss: MSE under the requested reduction.
        bias_gradients: ``bias_gradients[l][b]`` -- gradient of the loss with
            respect to layer ``l`` (aligned with ``SampledGraph.blocks`` order)
            age-bin bias ``b``.
        feature_gradients: Gradient of the loss with respect to each selected
            physical feature version, keyed by ``(node, effective_time)`` for
            :class:`FeatureHistory` sources (and ``(node, None)`` for plain
            :class:`~temporalfanout.feature_table.FeatureTable`).  Contributions
            from every context (and every microbatch) using the same physical
            version are summed.
        context_gradients: Gradient with respect to each local context's leaf
            vector, aligned with ``SampledGraph.contexts`` (single-sample calls).
        selected_versions: Version key selected for each local context.
        weights: Attention weights ``weights[l][row][edge]`` per block/row.
        ages: Edge ages ``ages[l][row][edge]`` used for bin assignment.
        sse: Sum of squared errors over all root occurrences and dimensions.
        reduction: Loss reduction used.
        parts: Per-microbatch :class:`AttentionResult` objects for grouped runs.
    """

    vectors: tuple[tuple[float, ...], ...]
    loss: float
    bias_gradients: tuple[tuple[float, ...], ...]
    feature_gradients: dict[tuple[Any, ...], tuple[float, ...]]
    context_gradients: tuple[tuple[float, ...], ...] = ()
    selected_versions: tuple[tuple[Any, ...], ...] = ()
    weights: tuple[tuple[tuple[float, ...], ...], ...] = ()
    ages: tuple[tuple[tuple[int, ...], ...], ...] = ()
    sse: float = 0.0
    reduction: str = 'mean'
    parts: tuple['AttentionResult', ...] = field(default=())

    @property
    def root_vectors(self) -> tuple[tuple[float, ...], ...]:
        return self.vectors

    @property
    def bias_grads(self) -> tuple[tuple[float, ...], ...]:
        return self.bias_gradients

    @property
    def version_gradients(self) -> dict[tuple[Any, ...], tuple[float, ...]]:
        return self.feature_gradients

    def bias_gradient(self, layer: int, bin_index: int) -> float:
        return self.bias_gradients[layer][bin_index]

    # Convenience tuple protocol: ``vectors, loss, bias_grads, feature_grads = result``.
    def __iter__(self):
        yield self.vectors
        yield self.loss
        yield self.bias_gradients
        yield self.feature_gradients

    def __getitem__(self, index):
        return (self.vectors, self.loss, self.bias_gradients, self.feature_gradients)[index]


# ---------------------------------------------------------------------------
# Feature / edge-time resolution
# ---------------------------------------------------------------------------

def resolve_leaves(sampled: SampledGraph, features: Any,
                   version_keys: Sequence[Any] | None = None):
    """Return ``(leaves, keys)`` for the sampled local contexts.

    Supported ``features`` sources:

    * :class:`FeatureHistory` -- strict as-of selected versions, keys are
      ``(node, effective_time)``;
    * :class:`~temporalfanout.feature_table.FeatureTable` -- node vectors,
      keys are ``(node, None)``;
    * a plain sequence of numeric vectors aligned with ``sampled.contexts``,
      optionally with explicit ``version_keys``.
    """
    contexts = sampled.contexts
    if version_keys is not None:
        keys = tuple(version_keys)
        if len(keys) != len(contexts):
            raise ValueError('version_keys must align with sampled contexts')
        if features is None:
            raise ValueError('explicit version_keys require explicit leaf vectors')
        leaves = tuple(_as_vector(vector) for vector in features)
        if len(leaves) != len(contexts):
            raise ValueError('leaf vectors must align with sampled contexts')
        return leaves, keys

    select = getattr(features, 'select', None)
    if callable(select):
        selected = [select(context) for context in contexts]
        leaves = tuple(item.vector for item in selected)
        keys = tuple(item.key for item in selected)
        return leaves, keys

    get = getattr(features, 'get', None)
    if callable(get):
        leaves = tuple(get(context.node) for context in contexts)
        keys = tuple((context.node, None) for context in contexts)
        return leaves, keys

    if isinstance(features, Sequence) and not isinstance(features, (str, bytes)):
        leaves = tuple(_as_vector(vector) for vector in features)
        if len(leaves) != len(contexts):
            raise ValueError('leaf vectors must align with sampled contexts')
        keys = tuple((index,) for index in range(len(contexts)))
        return leaves, keys

    raise TypeError('features must be a FeatureHistory, FeatureTable, or aligned vector sequence')


def _as_vector(raw: Any) -> tuple[float, ...]:
    if isinstance(raw, (int, float)) and not isinstance(raw, bool):
        raw = (raw,)
    values = tuple(float(number) for number in raw)
    if not values or any(not _finite(value) for value in values):
        raise ValueError('feature vectors must be nonempty and finite')
    return values


def edge_time_lookup(graph_or_times: Any):
    """Build ``position -> event time`` from a TemporalGraph or CSR times."""
    if graph_or_times is None:
        raise ValueError('edge times are required: pass the frozen TemporalGraph or its CSR times')
    endpoint = getattr(graph_or_times, 'endpoint', None)
    if callable(endpoint):
        def lookup(position: int) -> int:
            return int(endpoint(position)[1])
        return lookup
    if isinstance(graph_or_times, Sequence) and not isinstance(graph_or_times, (str, bytes)):
        times = tuple(int(value) for value in graph_or_times)
        def lookup(position: int) -> int:
            return times[position]
        return lookup
    if callable(graph_or_times):
        return lambda position: int(graph_or_times(position))
    raise TypeError('edge_times must be a TemporalGraph, a times sequence, or a callable')


# ---------------------------------------------------------------------------
# Engine: forward + reverse-mode backward for one fixed sampled graph
# ---------------------------------------------------------------------------

def _zeros(width: int) -> list[float]:
    return [0.0 for _ in range(width)]


def _softmax(edge_logits: Sequence[float]) -> tuple[float, ...]:
    peak = max(edge_logits)
    exponentials = [exp(value - peak) for value in edge_logits]
    denominator = fsum(exponentials)
    return tuple(value / denominator for value in exponentials)


def run_engine(sampled: SampledGraph,
               time_at,
               leaves: Sequence[tuple[float, ...]],
               labels: Sequence[tuple[float, ...]],
               scheme: AgeBins,
               biases: Sequence[Sequence[float]],
               self_weight: float,
               pred_grad_scale: float):
    """Forward attention aggregation and exact reverse-mode gradients.

    ``pred_grad_scale`` multiplies ``2 * (prediction - label)`` and is the
    chain-rule factor that turns the seed into ``d loss / d root vector`` for
    the caller's loss normalization.  Microbatch callers supply the global
    ``1 / (R_total * D)`` (or the matching reduction factor) so accumulated
    gradients equal the whole-group gradients.
    """
    if not 0.0 <= self_weight <= 1.0:
        raise ValueError('self weight must be between zero and one')
    contexts = sampled.contexts
    blocks = sampled.blocks
    layer_count = len(blocks)
    bin_count = scheme.num_bins
    leaf_vectors = tuple(_as_vector(vector) for vector in leaves)
    width = len(leaf_vectors[0])
    if any(len(vector) != width for vector in leaf_vectors):
        raise ValueError('all feature vectors must have the same width')
    label_vectors = tuple(_as_vector(label) for label in labels)
    if any(len(vector) != width for vector in label_vectors):
        raise ValueError('labels must have the same width as the root vectors')
    root_ids = sampled.root_ids
    if len(label_vectors) != len(root_ids):
        raise ValueError('one label is required for every root occurrence')
    bias_matrix = normalize_biases(biases, layer_count, bin_count)

    # ---- forward: blocks are applied from the outermost hop inward, exactly
    # as temporalfanout.embed does (reversed block order). -------------------
    state = [list(vector) for vector in leaf_vectors]
    caches: list[list[dict[str, Any]]] = [[] for _ in range(layer_count)]
    weights_by_layer: list[tuple[tuple[float, ...], ...]] = [None] * layer_count  # type: ignore
    ages_by_layer: list[tuple[tuple[int, ...], ...]] = [None] * layer_count  # type: ignore

    for layer in range(layer_count - 1, -1, -1):
        block = blocks[layer]
        row_caches: list[dict[str, Any]] = []
        weight_rows: list[tuple[float, ...]] = []
        age_rows: list[tuple[int, ...]] = []
        next_state = [list(vector) for vector in state]
        for row_index, target in enumerate(block.targets):
            start = block.offsets[row_index]
            end = block.offsets[row_index + 1]
            neighbors = block.neighbors[start:end]
            positions = block.edge_positions[start:end]
            parent_cutoff = contexts[target].cutoff
            ages = tuple(parent_cutoff - time_at(position) for position in positions)
            bin_ids = tuple(scheme.bin_of(age) for age in ages)
            age_rows.append(ages)
            parent = state[target]
            degree = len(neighbors)
            if degree == 0:
                next_state[target] = list(parent)
                row_caches.append({
                    'target': target, 'neighbors': (), 'bin_ids': (), 'ages': ages,
                    'weights': (), 'child_vectors': (), 'parent': parent,
                })
                weight_rows.append(())
                continue

            children = [state[neighbor] for neighbor in neighbors]
            logits = [
                fsum(parent[d] * child[d] for d in range(width)) + bias_matrix[layer][bin_id]
                for child, bin_id in zip(children, bin_ids)
            ]
            weights = _softmax(logits)
            pooled = [
                fsum(weights[e] * children[e][d] for e in range(degree))
                for d in range(width)
            ]
            output = [
                self_weight * parent[d] + (1.0 - self_weight) * pooled[d]
                for d in range(width)
            ]
            next_state[target] = output
            row_caches.append({
                'target': target,
                'neighbors': tuple(neighbors),
                'bin_ids': bin_ids,
                'ages': ages,
                'weights': weights,
                'child_vectors': children,
                'parent': parent,
            })
            weight_rows.append(weights)
        caches[layer] = row_caches
        weights_by_layer[layer] = tuple(weight_rows)
        ages_by_layer[layer] = tuple(age_rows)
        state = next_state

    # ---- root readout in root-occurrence order and the MSE seed ------------
    root_vectors = tuple(tuple(state[local]) for local in root_ids)
    sse = fsum(
        (root_vectors[p][d] - label_vectors[p][d]) ** 2
        for p in range(len(root_ids)) for d in range(width)
    )

    upstream = [_zeros(width) for _ in range(len(contexts))]
    for occurrence, local in enumerate(root_ids):
        error = [root_vectors[occurrence][d] - label_vectors[occurrence][d]
                 for d in range(width)]
        seed = pred_grad_scale * 2.0
        for d in range(width):
            upstream[local][d] += seed * error[d]

    # ---- backward: layers in block order (reverse of application) ----------
    bias_gradients = [_zeros(bin_count) for _ in range(layer_count)]
    for layer in range(layer_count):
        downstream = [_zeros(width) for _ in range(len(contexts))]
        for row_index, target in enumerate(blocks[layer].targets):
            go = upstream[target]
            cache = caches[layer][row_index]
            neighbors = cache['neighbors']
            degree = len(neighbors)
            if degree == 0:
                for d in range(width):
                    downstream[target][d] += go[d]
                continue

            weights = cache['weights']
            bin_ids = cache['bin_ids']
            children = cache['child_vectors']
            parent = cache['parent']

            grad_pooled = [(1.0 - self_weight) * go[d] for d in range(width)]
            grad_parent = [self_weight * go[d] for d in range(width)]

            grad_weight = [
                fsum(grad_pooled[d] * children[e][d] for d in range(width))
                for e in range(degree)
            ]
            weighted_grad_weight = fsum(weights[e] * grad_weight[e] for e in range(degree))

            for e in range(degree):
                # Softmax Jacobian: d logit_e / d loss from weight gradients.
                grad_logit = weights[e] * (grad_weight[e] - weighted_grad_weight)
                bias_gradients[layer][bin_ids[e]] += grad_logit
                neighbor = neighbors[e]
                for d in range(width):
                    # q = sum_j w_j c_j and s_e = p . c_e + beta_bin
                    downstream[neighbor][d] += (
                        weights[e] * grad_pooled[d] + grad_logit * parent[d]
                    )
                    grad_parent[d] += grad_logit * children[e][d]
            for d in range(width):
                downstream[target][d] += grad_parent[d]
        upstream = downstream

    context_gradients = tuple(tuple(vector) for vector in upstream)
    bias_gradients_tuple = tuple(tuple(vector) for vector in bias_gradients)
    return {
        'vectors': root_vectors,
        'sse': sse,
        'bias_gradients': bias_gradients_tuple,
        'context_gradients': context_gradients,
        'weights': tuple(weights_by_layer),
        'ages': tuple(ages_by_layer),
        'width': width,
    }


def _reduction_factors(reduction: str, root_count: int, width: int) -> tuple[float, float]:
    """Return ``(loss_factor, pred_grad_scale)``.

    The seed gradient is ``pred_grad_scale * 2 * error``; the loss itself is
    ``sse * loss_factor``.
    """
    if reduction == 'mean':  # mean over every root x dimension element
        denominator = root_count * width
        return 1.0 / denominator, 1.0 / denominator
    if reduction == 'sum':
        return 1.0, 1.0
    if reduction in ('root', 'root_mean'):  # mean of per-root squared-error sums
        if root_count == 0:
            return 0.0, 0.0
        return 1.0 / root_count, 1.0 / root_count
    raise ValueError("reduction must be 'mean', 'sum', or 'root'")


# ---------------------------------------------------------------------------
# Public single-sample entry (fixed SampledGraph -- the reference comparison)
# ---------------------------------------------------------------------------

def accumulate_version_gradients(keys: Sequence[Any],
                                context_gradients: Sequence[Sequence[float]]
                                ) -> dict[tuple[Any, ...], tuple[float, ...]]:
    """Sum per-context leaf gradients by physical version key."""
    buckets: dict[tuple[Any, ...], list[float]] = {}
    for index, key in enumerate(keys):
        gradient = context_gradients[index]
        bucket = buckets.get(key)
        if bucket is None:
            buckets[key] = list(gradient)
        else:
            for d, value in enumerate(gradient):
                bucket[d] += value
    return {key: tuple(values) for key, values in buckets.items()}


def attention_loss_and_gradients(sampled: SampledGraph,
                                features: Any,
                                labels: Sequence[Sequence[float]],
                                age_bins: Any,
                                biases: Sequence[Sequence[float]] | None = None,
                                *,
                                graph: Any = None,
                                edge_times: Any = None,
                                version_keys: Sequence[Any] | None = None,
                                self_weight: float = 0.5,
                                reduction: str = 'mean') -> AttentionResult:
    """Run attention aggregation on one already-sampled graph and differentiate.

    This is the entry point for checks that fix ``Sampler.sample(...)`` output
    and compare against an independent reference for that exact sampling
    result.  ``features`` is a :class:`FeatureHistory` (frozen revision feature
    store), a :class:`FeatureTable`, or vectors aligned with
    ``sampled.contexts``.  Edge event times are read from ``graph`` (the
    :class:`TemporalGraph` backing the sample) or ``edge_times`` (CSR time
    tuple / lookup).

    Returns an :class:`AttentionResult` with vectors, loss, per-layer age-bias
    gradients and summed selected-version gradients.
    """
    scheme = coerce_scheme(age_bins)
    if graph is None and edge_times is None:
        raise ValueError('provide graph= the TemporalGraph used for sampling, or edge_times=')
    time_at = edge_time_lookup(graph if graph is not None else edge_times)
    root_count = len(sampled.root_ids)
    if root_count == 0:
        if labels:
            raise ValueError('labels must align with root occurrences')
        return AttentionResult(
            vectors=(), loss=0.0,
            bias_gradients=tuple(tuple(row) for row in
                                 zero_biases(len(sampled.blocks), scheme.num_bins)),
            feature_gradients={}, selected_versions=(), reduction=reduction,
        )
    leaves, keys = resolve_leaves(sampled, features, version_keys)
    width = len(leaves[0])
    loss_factor, pred_scale = _reduction_factors(reduction, root_count, width)
    bias_matrix = normalize_biases(
        zero_biases(len(sampled.blocks), scheme.num_bins) if biases is None else biases,
        len(sampled.blocks), scheme.num_bins,
    )
    engine = run_engine(
        sampled, time_at, leaves, labels, scheme, bias_matrix,
        self_weight, pred_scale,
    )
    loss = engine['sse'] * loss_factor
    feature_gradients = accumulate_version_gradients(keys, engine['context_gradients'])
    return AttentionResult(
        vectors=engine['vectors'],
        loss=loss,
        bias_gradients=engine['bias_gradients'],
        feature_gradients=feature_gradients,
        context_gradients=engine['context_gradients'],
        selected_versions=tuple(keys),
        weights=engine['weights'],
        ages=engine['ages'],
        sse=engine['sse'],
        reduction=reduction,
    )


# Shorter alias matching the task vocabulary.
attention_on_sample = attention_loss_and_gradients
attention_embed = attention_loss_and_gradients


# ---------------------------------------------------------------------------
# Group entry on a frozen revision, with optional microbatch accumulation
# ---------------------------------------------------------------------------

def _unwrap_revision(revision: Any):
    """Accept a RevisionView or a ``(graph, feature_history)`` pair."""
    if isinstance(revision, tuple) and len(revision) == 2:
        graph, features = revision
        return graph, features
    graph = getattr(revision, 'graph', None)
    features = getattr(revision, 'features', None)
    if graph is None or features is None:
        raise TypeError('revision must be a RevisionView or a (TemporalGraph, FeatureHistory) pair')
    return graph, features


class AttentionTrainer:
    """Trainable attention aggregation bound to a frozen revision.

    The sampler configuration (graph, fanouts, seed) follows the existing
    :class:`~temporalfanout.sampler.Sampler` semantics: the per-target random
    substream depends only on ``(seed, depth, node, cutoff)``, so splitting
    the root group into microbatches reproduces the whole-group sampling and
    the accumulated loss/gradients are identical to the unsplit run.
    """

    def __init__(self,
                 revision: Any,
                 fanouts: Fanouts | Sequence[int],
                 age_bins: Any,
                 *,
                 seed: int = 0,
                 self_weight: float = 0.5,
                 biases: Sequence[Sequence[float]] | None = None):
        self.graph, self.features = _unwrap_revision(revision)
        self.fanouts = fanouts if isinstance(fanouts, Fanouts) else Fanouts(tuple(fanouts))
        self.age_scheme = coerce_scheme(age_bins)
        if type(seed) is not int:
            raise ValueError('seed must be an integer')
        self.seed = seed
        if not 0.0 <= self_weight <= 1.0:
            raise ValueError('self weight must be between zero and one')
        self.self_weight = self_weight
        self.sampler = Sampler(self.graph, self.fanouts, seed)
        self.biases = normalize_biases(
            zero_biases(len(self.fanouts.sizes), self.age_scheme.num_bins)
            if biases is None else biases,
            len(self.fanouts.sizes), self.age_scheme.num_bins,
        )

    def evaluate(self,
                 roots: Sequence[Context],
                 labels: Sequence[Sequence[float]],
                 *,
                 microbatch_size: int | None = None,
                 batch_size: int | None = None,
                 biases: Sequence[Sequence[float]] | None = None,
                 reduction: str = 'mean') -> AttentionResult:
        """Compute group vectors, MSE loss and gradients.

        ``microbatch_size`` (or ``batch_size``) splits root occurrences into
        contiguous microbatches; ``None`` evaluates the whole group with one
        sample.  Results are mathematically identical for every split.
        """
        size = microbatch_size if microbatch_size is not None else batch_size
        roots = tuple(roots)
        labels = tuple(labels)
        if len(labels) != len(roots):
            raise ValueError('one label is required for every root occurrence')
        if not roots:
            return AttentionResult(
                vectors=(), loss=0.0,
                bias_gradients=tuple(tuple(row) for row in
                                     zero_biases(len(self.fanouts.sizes),
                                                 self.age_scheme.num_bins)),
                feature_gradients={}, reduction=reduction,
            )
        bias_matrix = normalize_biases(
            self.biases if biases is None else biases,
            len(self.fanouts.sizes), self.age_scheme.num_bins,
        )
        width = len(_as_vector(labels[0]))
        root_count = len(roots)
        loss_factor, _ = _reduction_factors(reduction, root_count, width)
        # Gradient seed scale always uses the WHOLE group counts so that
        # per-microbatch gradients sum to the unsplit whole-group gradient.
        _, pred_scale = _reduction_factors(reduction, root_count, width)

        if size is None:
            sampled = self.sampler.sample(roots)
            return attention_loss_and_gradients(
                sampled, self.features, labels, self.age_scheme, bias_matrix,
                graph=self.graph, self_weight=self.self_weight, reduction=reduction,
            )

        if type(size) is not int or size < 1:
            raise ValueError('microbatch size must be a positive integer')

        all_vectors: list[tuple[float, ...]] = []
        total_sse = 0.0
        bias_acc = [[0.0 for _ in range(self.age_scheme.num_bins)]
                    for _ in range(len(self.fanouts.sizes))]
        version_acc: dict[tuple[Any, ...], list[float]] = {}
        parts: list[AttentionResult] = []
        for start in range(0, root_count, size):
            chunk_roots = roots[start:start + size]
            chunk_labels = labels[start:start + size]
            sampled = self.sampler.sample(chunk_roots)
            leaves, keys = resolve_leaves(sampled, self.features)
            engine = run_engine(
                sampled, edge_time_lookup(self.graph), leaves, chunk_labels,
                self.age_scheme, bias_matrix, self.self_weight, pred_scale,
            )
            all_vectors.extend(engine['vectors'])
            total_sse += engine['sse']
            for layer in range(len(self.fanouts.sizes)):
                for b, value in enumerate(engine['bias_gradients'][layer]):
                    bias_acc[layer][b] += value
            for index, key in enumerate(keys):
                gradient = engine['context_gradients'][index]
                bucket = version_acc.get(key)
                if bucket is None:
                    version_acc[key] = list(gradient)
                else:
                    for d, value in enumerate(gradient):
                        bucket[d] += value
            chunk_loss_factor = (
                1.0 / (len(chunk_roots) * width) if reduction == 'mean'
                else 1.0 / len(chunk_roots) if reduction == 'root'
                else 1.0
            )
            parts.append(AttentionResult(
                vectors=engine['vectors'],
                loss=engine['sse'] * chunk_loss_factor,
                bias_gradients=engine['bias_gradients'],
                feature_gradients=accumulate_version_gradients(keys, engine['context_gradients']),
                context_gradients=engine['context_gradients'],
                selected_versions=tuple(keys),
                weights=engine['weights'],
                ages=engine['ages'],
                sse=engine['sse'],
                reduction=reduction,
            ))

        feature_gradients = {key: tuple(values) for key, values in version_acc.items()}
        return AttentionResult(
            vectors=tuple(all_vectors),
            loss=total_sse * loss_factor,
            bias_gradients=tuple(tuple(row) for row in bias_acc),
            feature_gradients=feature_gradients,
            sse=total_sse,
            reduction=reduction,
            parts=tuple(parts),
        )

    # Convenience alias matching common model call style.
    def __call__(self, roots: Sequence[Context], labels: Sequence[Sequence[float]],
                 **kwargs) -> AttentionResult:
        return self.evaluate(roots, labels, **kwargs)


# Name aliases for the same trainable aggregator.
AttentionAggregator = AttentionTrainer
AttentionModel = AttentionTrainer
TrainableAttention = AttentionTrainer
AttentionLayer = AttentionTrainer


def attention_group(revision: Any,
                    roots: Sequence[Context],
                    labels: Sequence[Sequence[float]],
                    fanouts: Fanouts | Sequence[int],
                    age_bins: Any,
                    *,
                    seed: int = 0,
                    self_weight: float = 0.5,
                    biases: Sequence[Sequence[float]] | None = None,
                    microbatch_size: int | None = None,
                    batch_size: int | None = None,
                    reduction: str = 'mean') -> AttentionResult:
    """Functional form of :class:`AttentionTrainer.evaluate`."""
    return AttentionTrainer(
        revision, fanouts, age_bins, seed=seed,
        self_weight=self_weight, biases=biases,
    ).evaluate(
        roots, labels, microbatch_size=microbatch_size,
        batch_size=batch_size, reduction=reduction,
    )


# Functional aliases matching common task vocabulary.
attention_aggregate = attention_loss_and_gradients
train_attention = attention_group
