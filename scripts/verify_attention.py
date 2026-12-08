"""Bounded acceptance checks for trainable age-binned attention aggregation.

Run from the repository root:

    python3 -B -m scripts.verify_attention

The script validates the contract from the task statement:

* production vectors / loss / gradients agree with the independent scalar
  reference in ``scripts/attention_ref.py`` on the same sampled graph
  (absolute tolerance 1e-8);
* analytic gradients match finite-difference loss rates (absolute error
  <= 1e-6);
* boundary ownership, parallel edges, strict version cutoff, duplicate-root
  supervision and summed gradients for a shared physical version;
* microbatch splitting (several sizes) leaves the whole-group result unchanged.
"""

import json
import os
import sys
from math import fsum

# Allow both ``python3 -B -m scripts.verify_attention`` (from the repo root)
# and direct execution ``python3 scripts/verify_attention.py``.
_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from temporalfanout import (
    AgeBins,
    AttentionTrainer,
    Context,
    EdgeUpdate,
    Fanouts,
    FeatureHistory,
    FeatureUpdate,
    TemporalLedger,
    attention_loss_and_gradients,
    Sampler,
)
from temporalfanout.edge import Edge
from temporalfanout.fixtures import temporal_fixture
from temporalfanout.graph import TemporalGraph

from scripts.attention_ref import max_abs_diff, reference_attention, select_versions_independent

VECTOR_TOL = 1e-8
GRAD_RATE_TOL = 1e-6
MICROBATCH_TOL = 1e-10


def _compare_to_reference(result, sample, graph, leaves, keys, labels,
                          boundaries, ownership, biases, self_weight, reduction):
    ref = reference_attention(
        sample, graph._csr.times, leaves, keys, labels,
        boundaries, ownership, biases, self_weight, reduction,
    )
    errors = {
        'vectors': max_abs_diff(result.vectors, ref['vectors']),
        'loss': abs(result.loss - ref['loss']),
        'bias_gradients': max_abs_diff(result.bias_gradients, ref['bias_gradients']),
        'feature_gradients': max_abs_diff(result.feature_gradients, ref['feature_gradients']),
        'context_gradients': max_abs_diff(result.context_gradients, ref['context_gradients']),
        'weights': max_abs_diff(result.weights, ref['weights']),
    }
    worst = max(errors.values())
    if worst > VECTOR_TOL:
        raise AssertionError(f'reference mismatch beyond {VECTOR_TOL}: {errors}')
    return errors, ref


def check_table_fixture():
    graph, features = temporal_fixture()
    roots = [Context(10, 5), Context(50, 1), Context(10, 6), Context(10, 5)]
    labels = [(1.0, 2.0), (0.0, 0.0), (2.0, -1.0), (0.5, 1.5)]
    fanouts = Fanouts((2, 1))
    sample = Sampler(graph, fanouts, seed=4).sample(roots)
    boundaries = (1, 3)
    summary = {'ownership': {}, 'reductions': {}}
    for ownership in ('upper', 'lower'):
        bins = AgeBins(boundaries, ownership)
        biases = ((0.15, -0.25, 0.05), (0.0, -0.10, 0.20))
        summary['ownership'][ownership] = {}
        for reduction in ('mean', 'sum', 'root'):
            result = attention_loss_and_gradients(
                sample, features, labels, bins, biases,
                graph=graph, self_weight=0.5, reduction=reduction,
            )
            leaves = [features.get(context.node) for context in sample.contexts]
            keys = [(context.node, None) for context in sample.contexts]
            errors, _ = _compare_to_reference(
                result, sample, graph, leaves, keys, labels,
                boundaries, ownership, biases, 0.5, reduction,
            )
            summary['ownership'][ownership][reduction] = errors
            summary['reductions'][reduction] = result.loss
            # Softmax weights must be normalized per nonempty row.
            for layer_rows in result.weights:
                for row_weights in layer_rows:
                    if row_weights:
                        assert abs(fsum(row_weights) - 1.0) < 1e-12
    return summary


def _build_revision_world():
    """A frozen ledger revision with parallel edges and versioned features."""
    ledger = TemporalLedger([10, 20, 30, 40, 50], feature_width=2, retain=8)
    edges = [
        ('e10-20-t1', Edge(10, 20, 1)),
        ('e10-20-t3-a', Edge(10, 20, 3)),
        ('e10-20-t3-b', Edge(10, 20, 3)),  # parallel duplicate event edge
        ('e10-30-t5', Edge(10, 30, 5)),
        ('e20-40-t1', Edge(20, 40, 1)),
        ('e20-30-t2', Edge(20, 30, 2)),
        ('e30-40-t4', Edge(30, 40, 4)),
        ('e10-40-t8', Edge(10, 40, 8)),
    ]
    features = [
        FeatureUpdate(10, 0, (2.0, 0.0)),
        FeatureUpdate(10, 4, (7.0, 1.0)),
        FeatureUpdate(10, 6, (9.0, 9.0)),  # equal to cutoff
        FeatureUpdate(20, 0, (0.0, 2.0)),
        FeatureUpdate(20, 3, (1.0, 1.0)),  # equal to cutoff
        FeatureUpdate(30, 0, (4.0, 2.0)),
        FeatureUpdate(40, 0, (2.0, 4.0)),
        FeatureUpdate(50, 0, (1.0, 3.0)),
    ]
    view = ledger.commit(
        expected=0,
        edges=[EdgeUpdate(eid, edge) for eid, edge in edges],
        features=features,
    )
    updates = {
        (10, 0): (2.0, 0.0), (10, 4): (7.0, 1.0), (10, 6): (9.0, 9.0),
        (20, 0): (0.0, 2.0), (20, 3): (1.0, 1.0), (30, 0): (4.0, 2.0),
        (40, 0): (2.0, 4.0), (50, 0): (1.0, 3.0),
    }
    roots = [
        Context(10, 4), Context(10, 5), Context(10, 6),
        Context(10, 5), Context(20, 3),
    ]
    labels = [(3.0, 0.0), (7.0, 2.0), (8.0, 1.0), (6.0, 1.0), (0.0, 3.0)]
    return ledger, view, updates, roots, labels


def check_revision_and_versions():
    _, view, updates, roots, labels = _build_revision_world()
    boundaries = (1, 3, 5)
    ownership = 'upper'
    bins = AgeBins(boundaries, ownership)
    biases = ((0.20, -0.30, 0.10, 0.05), (0.05, 0.15, -0.20, 0.10))
    fanouts = Fanouts((8, 8))
    sample = Sampler(view.graph, fanouts, seed=11).sample(roots)

    result = attention_loss_and_gradients(
        sample, view.features, labels, bins, biases,
        graph=view.graph, self_weight=0.5, reduction='mean',
    )
    leaves, keys = select_versions_independent(view.features, sample.contexts)
    errors, ref = _compare_to_reference(
        result, sample, view.graph, leaves, keys, labels,
        boundaries, ownership, biases, 0.5, 'mean',
    )

    # Strict as-of: equal-time and later versions never contribute.
    version_by_context = {i: key for i, key in enumerate(result.selected_versions)}
    context_by_key_cutoff = {
        (c.node, c.cutoff): i for i, c in enumerate(sample.contexts)
    }
    assert version_by_context[context_by_key_cutoff[(10, 6)]] == (10, 4), \
        'version effective exactly at cutoff must be excluded'
    assert version_by_context[context_by_key_cutoff[(10, 4)]] == (10, 0)
    assert version_by_context[context_by_key_cutoff[(20, 3)]] == (20, 0), \
        'node-20 version at effective=3 equals cutoff 3 and must be excluded'
    assert (10, 6) not in result.feature_gradients, 'later/equal version must get no gradient'
    assert (20, 3) not in result.feature_gradients

    # The physical version (10,4) is selected by contexts C(10,5) and C(10,6);
    # its returned gradient must be the sum of those context leaf gradients.
    shared_indices = [i for i, key in enumerate(result.selected_versions) if key == (10, 4)]
    assert len(shared_indices) >= 2, shared_indices
    summed = [0.0, 0.0]
    for i in shared_indices:
        for d in range(2):
            summed[d] += result.context_gradients[i][d]
    for d in range(2):
        assert abs(result.feature_gradients[(10, 4)][d] - summed[d]) < 1e-15

    # High-level frozen-revision entry must match the fixed-sample core exactly.
    via_view = view.attention(roots, labels, fanouts, bins, seed=11, biases=biases)
    assert max_abs_diff(via_view.vectors, result.vectors) == 0.0
    assert abs(via_view.loss - result.loss) == 0.0
    assert max_abs_diff(via_view.bias_gradients, result.bias_gradients) == 0.0
    assert max_abs_diff(via_view.feature_gradients, result.feature_gradients) == 0.0

    return {
        'reference_max_errors': errors,
        'selected_versions': [list(k) for k in result.selected_versions],
        'shared_version_uses': shared_indices,
        'loss': result.loss,
        'bias_gradients': [list(row) for row in result.bias_gradients],
        'feature_gradients': {f'{k[0]}@{k[1]}': list(v) for k, v in result.feature_gradients.items()},
    }


def check_parallel_edges_and_boundaries():
    graph = TemporalGraph.build(
        (1, 2),
        [Edge(1, 2, 1), Edge(1, 2, 1), Edge(1, 2, 2), Edge(1, 2, 2)],
    )
    history = FeatureHistory({(1, 0): (1.0,), (2, 0): (2.0,)})
    roots = [Context(1, 3)]
    sample = Sampler(graph, Fanouts((8,)), seed=0).sample(roots)
    labels = [(5.0,)]

    upper = AgeBins((0, 2), 'upper')
    lower = AgeBins((0, 2), 'lower')
    # Bin assignment unit contract.  With boundaries (0, 2) and 'upper'
    # (left-closed), age 0 sits on boundary 0 and belongs to bin 1.
    assert [upper.bin_of(a) for a in (0, 1, 2, 3)] == [1, 1, 2, 2]
    assert [lower.bin_of(a) for a in (0, 1, 2, 3)] == [0, 1, 1, 2]
    assert AgeBins((1,), 'upper').bin_of(1) == 1
    assert AgeBins((1,), 'lower').bin_of(1) == 0

    biases_upper = ((0.3, -0.4, 0.1),)
    result = attention_loss_and_gradients(
        sample, history, labels, upper, biases_upper, graph=graph,
    )
    assert result.ages[0][0] == (2, 2, 1, 1), result.ages
    weights = result.weights[0][0]
    assert len(weights) == 4 and abs(fsum(weights) - 1.0) < 1e-12
    assert weights[0] == weights[1] and weights[2] == weights[3]
    errors_upper, _ = _compare_to_reference(
        result, sample, graph,
        [history.select(c).vector for c in sample.contexts],
        [history.select(c).key for c in sample.contexts],
        labels, (0, 2), 'upper', biases_upper, 0.5, 'mean',
    )

    # Right-closed ownership puts every age here in bin 1 -> uniform weights.
    biases_lower = ((0.0, 0.7, -0.3),)
    result_lower = attention_loss_and_gradients(
        sample, history, labels, lower, biases_lower, graph=graph,
    )
    assert all(abs(w - 0.25) < 1e-12 for w in result_lower.weights[0][0]), \
        result_lower.weights
    errors_lower, _ = _compare_to_reference(
        result_lower, sample, graph,
        [history.select(c).vector for c in sample.contexts],
        [history.select(c).key for c in sample.contexts],
        labels, (0, 2), 'lower', biases_lower, 0.5, 'mean',
    )

    # Duplicate root occurrences with different labels are counted separately.
    dup_roots = [Context(1, 3), Context(1, 3)]
    dup_labels = [(5.0,), (1.0,)]
    dup_sample = Sampler(graph, Fanouts((8,)), seed=0).sample(dup_roots)
    dup_result = attention_loss_and_gradients(
        dup_sample, history, dup_labels, upper, biases_upper, graph=graph,
    )
    assert dup_result.vectors[0] == dup_result.vectors[1]
    single = attention_loss_and_gradients(
        sample, history, labels, upper, biases_upper, graph=graph, reduction='mean',
    )
    # R=2,D=1 mean loss = (e1^2 + e2^2)/2 with e1 from the shared vector.
    v = dup_result.vectors[0][0]
    expected_loss = ((v - 5.0) ** 2 + (v - 1.0) ** 2) / 2.0
    assert abs(dup_result.loss - expected_loss) < 1e-12
    dup_errors, _ = _compare_to_reference(
        dup_result, dup_sample, graph,
        [history.select(c).vector for c in dup_sample.contexts],
        [history.select(c).key for c in dup_sample.contexts],
        dup_labels, (0, 2), 'upper', biases_upper, 0.5, 'mean',
    )
    return {
        'parallel_weights_upper': list(result.weights[0][0]),
        'reference_errors_upper': errors_upper,
        'reference_errors_lower': errors_lower,
        'duplicate_root_loss': dup_result.loss,
        'duplicate_reference_errors': dup_errors,
    }


def _fd_rate_check(loss_fn, grad, delta):
    """Central finite-difference derivative vs analytic gradient coordinate."""
    plus = loss_fn(grad + delta)
    minus = loss_fn(grad - delta)
    return (plus - minus) / (2.0 * delta)


def check_gradients_finite_difference():
    _, view, updates, roots, labels = _build_revision_world()
    bins = AgeBins((1, 3, 5), 'upper')
    biases = ((0.20, -0.30, 0.10, 0.05), (0.05, 0.15, -0.20, 0.10))
    sample = Sampler(view.graph, Fanouts((8, 8)), seed=11).sample(roots)
    result = attention_loss_and_gradients(
        sample, view.features, labels, bins, biases, graph=view.graph,
    )

    max_bias_rate_error = 0.0
    eps = 1e-6

    def loss_with_biases(matrix):
        return attention_loss_and_gradients(
            sample, view.features, labels, bins, matrix, graph=view.graph,
        ).loss

    base = [list(row) for row in biases]
    for layer in range(2):
        for b in range(4):
            analytic = result.bias_gradients[layer][b]

            def coord_loss(value, layer=layer, b=b):
                matrix = [row[:] for row in base]
                matrix[layer][b] = value
                return loss_with_biases(matrix)

            fd = _fd_rate_check(coord_loss, base[layer][b], eps)
            max_bias_rate_error = max(max_bias_rate_error, abs(fd - analytic))
            # Directional one-sided rate at a small step must also agree.
            step = 1e-5
            actual_rate = (coord_loss(base[layer][b] + step) - coord_loss(base[layer][b])) / step
            max_bias_rate_error = max(
                max_bias_rate_error, abs(actual_rate - analytic),
            )

    max_version_rate_error = 0.0
    for key in ((10, 4), (20, 0), (30, 0), (10, 0)):
        node, effective = key
        base_vector = updates[key]
        for d in range(2):
            analytic = result.feature_gradients[key][d]

            def history_with(delta, key=key, d=d, base_vector=base_vector):
                perturbed = dict(updates)
                perturbed[key] = tuple(
                    value + (delta if index == d else 0.0)
                    for index, value in enumerate(base_vector)
                )
                return FeatureHistory(perturbed)

            def version_loss(delta):
                return attention_loss_and_gradients(
                    sample, history_with(delta), labels, bins, biases,
                    graph=view.graph,
                ).loss

            fd = _fd_rate_check(version_loss, 0.0, eps)
            max_version_rate_error = max(max_version_rate_error, abs(fd - analytic))
            step = 1e-5
            actual_rate = (version_loss(step) - version_loss(0.0)) / step
            max_version_rate_error = max(
                max_version_rate_error, abs(actual_rate - analytic),
            )

    if max_bias_rate_error > GRAD_RATE_TOL:
        raise AssertionError(f'bias gradient rate check failed: {max_bias_rate_error}')
    if max_version_rate_error > GRAD_RATE_TOL:
        raise AssertionError(f'version gradient rate check failed: {max_version_rate_error}')
    return {
        'max_bias_gradient_rate_error': max_bias_rate_error,
        'max_version_gradient_rate_error': max_version_rate_error,
        'fd_epsilon': eps,
        'threshold': GRAD_RATE_TOL,
    }


def check_microbatch_invariance():
    _, view, _, roots, labels = _build_revision_world()
    bins = AgeBins((1, 3, 5), 'upper')
    biases = ((0.20, -0.30, 0.10, 0.05), (0.05, 0.15, -0.20, 0.10))
    fanouts = Fanouts((8, 8))
    trainer = AttentionTrainer(view, fanouts, bins, seed=11, biases=biases)
    whole = trainer.evaluate(roots, labels)  # microbatch_size=None
    sizes = (1, 2, 3, 4, 5)
    worst = 0.0
    per_size = {}
    for size in sizes:
        part = trainer.evaluate(roots, labels, microbatch_size=size)
        errors = {
            'vectors': max_abs_diff(part.vectors, whole.vectors),
            'loss': abs(part.loss - whole.loss),
            'bias_gradients': max_abs_diff(part.bias_gradients, whole.bias_gradients),
            'feature_gradients': max_abs_diff(part.feature_gradients, whole.feature_gradients),
        }
        worst = max(worst, max(errors.values()))
        per_size[size] = errors
        if max(errors.values()) > MICROBATCH_TOL:
            raise AssertionError(f'microbatch size {size} changed the result: {errors}')
        # The accumulated parts must cover every root occurrence exactly once.
        assert sum(len(p.vectors) for p in part.parts) == len(roots)
    # Budgeted sampling + FeatureTable tuple source under splitting as well.
    graph, features = temporal_fixture()
    table_roots = [Context(10, 5), Context(50, 1), Context(10, 6), Context(10, 5)]
    table_labels = [(1.0, 2.0), (0.0, 0.0), (2.0, -1.0), (0.5, 1.5)]
    table_bins = AgeBins((1, 3), 'lower')
    table_biases = ((0.15, -0.25, 0.05), (0.0, -0.10, 0.20))
    table_trainer = AttentionTrainer((graph, features), Fanouts((2, 1)), table_bins,
                                     seed=4, biases=table_biases)
    table_whole = table_trainer.evaluate(table_roots, table_labels)
    for size in (1, 2, 3):
        part = table_trainer.evaluate(table_roots, table_labels, microbatch_size=size)
        error = max(
            max_abs_diff(part.vectors, table_whole.vectors),
            abs(part.loss - table_whole.loss),
            max_abs_diff(part.bias_gradients, table_whole.bias_gradients),
            max_abs_diff(part.feature_gradients, table_whole.feature_gradients),
        )
        worst = max(worst, error)
        if error > MICROBATCH_TOL:
            raise AssertionError(f'table microbatch size {size} changed result: {error}')
    # batch_size alias must work too.
    alias = view.attention(roots, labels, fanouts, bins, seed=11,
                           biases=biases, batch_size=2)
    if max_abs_diff(alias.vectors, whole.vectors) > MICROBATCH_TOL:
        raise AssertionError('batch_size alias path diverged')
    return {'worst_abs_difference': worst, 'per_microbatch': {str(k): v for k, v in per_size.items()}}


def run_checks():
    report = {
        'table_fixture': check_table_fixture(),
        'revision_versions': check_revision_and_versions(),
        'parallel_and_boundaries': check_parallel_edges_and_boundaries(),
        'finite_difference_gradients': check_gradients_finite_difference(),
        'microbatch_invariance': check_microbatch_invariance(),
        'tolerances': {'reference_abs': VECTOR_TOL, 'gradient_rate_abs': GRAD_RATE_TOL,
                      'microbatch_abs': MICROBATCH_TOL},
        'status': 'pass',
    }
    return report


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    if argv and argv[0] in ('-h', '--help'):
        print('usage: python3 -B -m scripts.verify_attention')
        return 0
    report = run_checks()
    print(json.dumps({'attention': report}, sort_keys=True, indent=2))
    return 0


if __name__ == '__main__':
    try:
        sys.exit(main())
    except Exception as exc:  # noqa: BLE001 - report any contract failure
        print(json.dumps({'attention': {'status': 'fail', 'error': repr(exc)}},
                         sort_keys=True), file=sys.stderr)
        raise
