import argparse
import json
import platform
from unittest import TestCase

from temporalfanout import BatchLoader, Context, Edge, FeatureTable, Fanouts, Sampler, TemporalGraph, embed
from temporalfanout.fixtures import temporal_fixture


def index():
    graph, _ = temporal_fixture()
    choices = tuple(graph.endpoint(offset) for offset in graph.candidates(10, 5))
    assert choices == ((20, 1), (20, 3))
    assert not graph.candidates(50, 100)
    assert not graph.candidates(10, 1)
    with TestCase().assertRaises(ValueError):
        TemporalGraph.build([1], [Edge(1, 2, 5)])
    with TestCase().assertRaises(ValueError):
        graph.candidates(6, 1)
    return {'visible_below_cutoff': choices, 'same_time_excluded': True, 'missing_node_rejected': True}


def fanout():
    graph, _ = temporal_fixture()
    roots = [Context(10, 6), Context(50, 1)]
    sampler = Sampler(graph, Fanouts((2, 1)), seed=17)
    sample = sampler.sample(roots)
    assert sample == sampler.sample(roots)
    for degree, block in zip((2, 1), sample.blocks, strict=True):
        for i, target in enumerate(block.targets):
            neighbors = block.row(i)
            assert len(neighbors) <= degree
            assert all(sample.contexts[n].cutoff < sample.contexts[target].cutoff for n in neighbors)
    empty = Sampler(graph, Fanouts((0, 0))).sample(roots)
    assert len(empty.contexts) == 2 and not any(b.neighbors for b in empty.blocks)
    return {'edges': tuple(len(b.neighbors) for b in sample.blocks), 'strictly_causal': True, 'zero_budget_root_count': len(empty.root_ids)}


def remap():
    graph, _ = temporal_fixture()
    roots = [Context(10, 5), Context(10, 6), Context(10, 5)]
    sample = Sampler(graph, Fanouts((8, 8))).sample(roots)
    assert sample.root_ids == (0, 1, 0)
    by_node = [item.cutoff for item in sample.contexts if item.node == 20]
    assert by_node == [1, 3]
    assert len(sample.blocks[0].row(0)) == 2 and len(sample.blocks[0].row(1)) == 3
    return {'root_ids': sample.root_ids, 'cutoffs_for_neighbor_20': by_node, 'unique_contexts': len(sample.contexts)}


def aggregate():
    graph, features = temporal_fixture()
    roots = (Context(10, 5), Context(50, 1))
    sample = Sampler(graph, Fanouts((8, 8))).sample(roots)
    values = embed(sample, features)
    assert values == ((1.125, 1.875), (1.0, 3.0)), values
    with TestCase().assertRaises(ValueError):
        embed(sample, FeatureTable({10: (1, 0), 50: (2, 0)}))
    return {'root_vectors': values, 'isolated_node_keeps_features': True, 'missing_feature_rejected': True}


def partition():
    graph, features = temporal_fixture()
    roots = (Context(10, 5), Context(50, 1), Context(10, 6), Context(10, 5))
    loader = BatchLoader(Sampler(graph, Fanouts((2, 1)), seed=4), features)
    alone = tuple(loader.run(roots, 1))
    together = tuple(loader.run(roots, 3))
    assert tuple(v for batch in alone for v in batch.vectors) == tuple(v for batch in together for v in batch.vectors)
    assert [item for batch in together for item in batch.roots] == list(roots)
    assert list(loader.run([], 2)) == []
    with TestCase().assertRaises(ValueError):
        list(loader.run(roots, 0))
    return {'batch_counts': [len(alone), len(together)], 'same_root_vectors': True, 'root_count': len(roots)}


def graph_revisions():
    from temporalfanout import EdgeUpdate, FeatureUpdate, TemporalLedger

    ledger = TemporalLedger([10, 20, 30], feature_width=1, retain=2)
    old = ledger.commit(expected=0, edges=[EdgeUpdate('journey', Edge(10, 20, 2))],
                        features=[FeatureUpdate(10, 0, (1,)), FeatureUpdate(20, 0, (3,)),
                                  FeatureUpdate(30, 0, (5,)), FeatureUpdate(10, 4, (9,))])
    return ledger, old


def as_of_features():
    _, view = graph_revisions()
    early, late = Context(10, 4), Context(10, 5)
    batch = next(iter(view.loader(Fanouts((1,))).run([early, late], 2)))
    assert batch.roots == (early, late) and batch.vectors == ((2.0,), (6.0,))
    return {'vectors': batch.vectors, 'cutoffs': [root.cutoff for root in batch.roots]}


def revision_isolation():
    from temporalfanout import EdgeUpdate, FeatureUpdate

    ledger, old = graph_revisions()
    new = ledger.commit(expected=1, edges=[EdgeUpdate('journey', Edge(10, 30, 2))],
                        features=[FeatureUpdate(30, 0, (11,))])
    root = (Context(10, 4),)
    previous = next(iter(old.loader(Fanouts((1,))).run(root, 1))).vectors
    current = next(iter(new.loader(Fanouts((1,))).run(root, 1))).vectors
    assert previous == ((2.0,),) and current == ((6.0,),)
    return {'old': previous, 'new': current}


def revision_rejection():
    from temporalfanout import EdgeUpdate, FeatureUpdate, StaleRevision

    ledger, old = graph_revisions()
    with TestCase().assertRaises(StaleRevision):
        ledger.commit(expected=0, edges=[EdgeUpdate('journey', None)])
    with TestCase().assertRaises(ValueError):
        ledger.commit(expected=1, edges=[EdgeUpdate('journey', None)], features=[FeatureUpdate(10, 1, (1, 2))])
    assert ledger.snapshot() is old and old.graph.candidates(10, 4)
    new = ledger.commit(expected=1, edges=[EdgeUpdate('journey', None)])
    assert not new.graph.candidates(10, 4)
    return {'retraction_revision': new.revision, 'partial_commit_prevented': True}


def keep_page_snapshot():
    from temporalfanout import BatchReplay, EdgeUpdate, FeatureUpdate

    ledger, view = graph_revisions()
    roots = [Context(10, tick) for tick in (4, 5, 6)]
    first_reader = BatchReplay(view, roots, Fanouts((1,)))
    first = first_reader.read(page_size=1, batch_size=1)
    ledger.commit(expected=1, edges=[EdgeUpdate('journey', None)])
    latest = ledger.commit(expected=2, features=[FeatureUpdate(10, 0, (7,))])
    with TestCase().assertRaises(ValueError):
        ledger.snapshot(1)
    with TestCase().assertRaises(ValueError):
        BatchReplay(latest, roots, Fanouts((1,))).read(page_size=2, batch_size=2, cursor=first.next_cursor)
    rest = first_reader.read(page_size=2, batch_size=2, cursor=first.next_cursor)
    assert rest.batches[0].vectors == ((6.,), (6.,)) and rest.next_cursor is None
    return {'page_revision': first.next_cursor.revision, 'current_revision': latest.revision}


def feature_tombstone():
    from temporalfanout import FeatureUpdate

    ledger, old = graph_revisions()
    latest = ledger.commit(expected=1, features=[FeatureUpdate(20, 1, None)])
    assert latest.features.get_for(Context(20, 1)) == (3.,)
    assert old.features.get_for(Context(20, 2)) == (3.,)
    with TestCase().assertRaises(ValueError):
        latest.features.get_for(Context(20, 2))
    return {'last_visible_cutoff': 1, 'masked_after': 1}


def recency():
    """Recency-priority mode: monotone inclusion probabilities, replay and isolation."""
    from temporalfanout import AuditTrail, BatchLoader, Context, Fanouts, Sampler, embed
    from temporalfanout.fixtures import recency_fixture

    graph, features, roots = recency_fixture()
    root = roots[0]
    fanouts = Fanouts((2, 2))
    sampler = Sampler(graph, fanouts, seed=11, mode='recency')
    sample = sampler.sample([root])
    replay = Sampler(graph, fanouts, seed=11, mode='recency').sample([root])
    assert sample == replay
    assert embed(sample, features) == embed(replay, features)

    nb = next(audit for audit in sample.neighborhoods
              if audit.depth == 0 and audit.target == root)
    times = [graph.endpoint(position)[1] for position in nb.positions]
    earliest = times.index(min(times))
    latest = len(times) - 1 - times[::-1].index(max(times))
    assert nb.size == 5 and nb.budget == 2 and len(nb.probabilities) == 5
    assert all(probability > 0.0 for probability in nb.probabilities)
    assert nb.probabilities[latest] > nb.probabilities[earliest]
    assert abs(sum(nb.probabilities) - 2.0) < 1e-12
    for record in sample.event_audits:
        table = next(audit for audit in sample.neighborhoods
                     if audit.depth == record.depth and audit.target == record.target)
        assert record.inclusion_probability == table.probability_at(record.position)
        assert record.neighborhood_size == table.size and record.budget == table.budget
        assert record.ht_weight == 1.0 / (table.size * record.inclusion_probability)

    seeds = 800
    frequencies = [0] * nb.size
    for seed in range(seeds):
        drawn = Sampler(graph, fanouts, seed=seed, mode='recency').sample([root])
        row = drawn.neighborhoods[0]
        assert row.depth == 0 and row.target == root and len(row.selected) == 2
        assert len(set(row.selected)) == 2
        assert tuple(row.probabilities) == tuple(nb.probabilities)
        for position_index, position in enumerate(row.positions):
            if position in row.selected:
                frequencies[position_index] += 1
    empirical = [count / seeds for count in frequencies]
    assert all(abs(observed - reported) < 0.12
               for observed, reported in zip(empirical, nb.probabilities, strict=True))

    batch_roots = [Context(1, 100), Context(1, 50), Context(1, 100), Context(3, 20), Context(2, 10)]

    def flattened(batch_size):
        loader = BatchLoader(Sampler(graph, fanouts, seed=42, mode='recency'), features)
        return tuple(vector for batch in loader.run(batch_roots, batch_size) for vector in batch.vectors)

    assert flattened(1) == flattened(3) == flattened(5)

    order_a = [Context(1, 100), Context(1, 50), Context(3, 20)]
    order_b = [Context(3, 20), Context(1, 100), Context(1, 50)]

    def by_context(order):
        drawn = Sampler(graph, Fanouts((2, 2)), seed=99, mode='recency').sample(order)
        return dict(zip(order, embed(drawn, features), strict=True))

    mapped_a, mapped_b = by_context(order_a), by_context(order_b)
    assert all(all(abs(a - b) < 1e-15 for a, b in zip(mapped_a[ctx], mapped_b[ctx]))
               for ctx in order_a)

    uniform_default = Sampler(graph, fanouts, seed=11).sample([root])
    uniform_explicit = Sampler(graph, fanouts, seed=11, mode='uniform').sample([root])
    assert uniform_default == uniform_explicit
    assert all(not block.weighted for block in uniform_default.blocks)

    trail = AuditTrail(sample)
    assert trail.neighborhood(1, 100, depth=0).size == 5
    first = trail.event(nb.selected[0], node=1, cutoff=100, depth=0)
    assert first.inclusion_probability > 0 and first.neighborhood_size == 5
    assert trail.reproduce(features) == embed(sample, features)

    return {
        'pi_by_time': [{'time': time, 'probability': probability}
                       for time, probability in zip(times, nb.probabilities, strict=True)],
        'latest_gt_earliest': nb.probabilities[latest] > nb.probabilities[earliest],
        'all_positive': all(p > 0 for p in nb.probabilities),
        'empirical_frequencies': empirical,
        'replay_equal': True,
        'batch_size_invariant': True,
        'order_invariant': True,
        'uniform_mode_unchanged': True,
        'audit_records': len(sample.event_audits),
    }


def unbiased():
    """Exact expectation of recency aggregation equals the strict causal full reference."""
    from temporalfanout import Fanouts, RecencyPolicy, Sampler, embed, enumerated_expected_embed
    from temporalfanout.fixtures import recency_fixture

    graph, features, roots = recency_fixture()
    root = roots[0]
    policy = RecencyPolicy(2.0)

    def reference(sizes):
        full = Sampler(graph, Fanouts(sizes), seed=0, mode='uniform').sample([root])
        return embed(full, features, 0.5)

    def expectation(sizes):
        expected, mass = enumerated_expected_embed(
            graph, [root], Fanouts(sizes), features, 0.5, policy)
        assert abs(mass - 1.0) < 1e-9, mass
        return expected[0]

    errors = {}
    for label, sizes in (('single_hop', (2,)), ('two_hop', (2, 2)),
                         ('two_hop_mixed', (1, 2)), ('two_hop_small', (1, 1))):
        expected = expectation(sizes)
        full = reference(tuple(64 for _ in sizes))[0]
        error = max(abs(a - b) for a, b in zip(expected, full, strict=True))
        errors[label] = error
        assert error <= 1e-10, (label, error, expected, full)

    seeds = 2000
    accumulator = None
    for seed in range(seeds):
        drawn = Sampler(graph, Fanouts((2, 2)), seed=seed, mode='recency').sample([root])
        vector = embed(drawn, features, 0.5)[0]
        accumulator = vector if accumulator is None else tuple(
            value + component for value, component in zip(accumulator, vector, strict=True))
    monte_carlo_mean = tuple(value / seeds for value in accumulator)
    reference_two = reference((64, 64))[0]
    mc_error = max(abs(a - b) for a, b in zip(monte_carlo_mean, reference_two, strict=True))
    assert mc_error < 0.15, mc_error

    return {
        'max_abs_error': errors,
        'tolerance': 1e-10,
        'monte_carlo_seeds': seeds,
        'monte_carlo_mean_error_loose_sanity': mc_error,
        'monte_carlo_mean': monte_carlo_mean,
        'full_reference': reference_two,
    }


def delivery():
    """A graph-detached consumer rebuilds the built-in vectors from delivery fields."""
    import json
    from math import fsum

    from temporalfanout import (AuditTrail, Fanouts, Sampler, delivery_json,
                                delivery_payload, embed)
    from temporalfanout.fixtures import recency_fixture

    graph, features, roots = recency_fixture()
    sample = Sampler(graph, Fanouts((2, 2)), seed=11, mode='recency').sample([roots[0]])
    payload = delivery_payload(sample)
    encoded = delivery_json(sample)
    decoded = json.loads(encoded)
    assert decoded == json.loads(json.dumps(payload, sort_keys=True))
    event_rows = [event for block in payload['blocks'] for event in block['events']]
    assert event_rows and all(
        event['inclusion_probability'] > 0 and event['neighborhood_size'] >= 1
        and (event['budget'] < event['neighborhood_size']
             or event['inclusion_probability'] == 1.0)
        for event in event_rows
    )
    assert all(len(nb['selected']) == min(nb['budget'], nb['size'])
               for nb in payload['neighborhoods'])
    assert all('probabilities' in neighborhood and 'size' in neighborhood
               for neighborhood in payload['neighborhoods'])

    def rebuild_from_delivery(delivered, table, self_weight=0.5):
        # Only delivered contexts/blocks and the consumer's feature table are used.
        values = {index: table.get(context.node)
                  for index, context in enumerate(delivered.contexts)}
        for block in reversed(delivered.blocks):
            updated = {}
            for row, target in enumerate(block.targets):
                neighbors = block.row(row)
                own = values[target]
                if neighbors:
                    weights = block.row_weights(row)
                    columns = zip(*(values[neighbor] for neighbor in neighbors), strict=True)
                    pooled = tuple(fsum(w * value for w, value in zip(weights, column, strict=True))
                                   for column in columns)
                    updated[target] = tuple(
                        self_weight * own_value + (1 - self_weight) * pooled_value
                        for own_value, pooled_value in zip(own, pooled, strict=True))
                else:
                    updated[target] = own
            values = updated
        return tuple(values[local] for local in delivered.root_ids)

    rebuilt = rebuild_from_delivery(sample, features)
    built_in = embed(sample, features)
    assert all(abs(a - b) < 1e-15 for a, b in zip(rebuilt[0], built_in[0], strict=True))
    trail = AuditTrail(sample)
    assert trail.reproduce(features) == built_in
    return {
        'delivered_events': len(event_rows),
        'neighborhood_tables': len(payload['neighborhoods']),
        'rebuild_matches_builtin': True,
        'rebuilt_vectors': rebuilt,
        'json_bytes': len(encoded),
    }


WORKFLOWS = {'index': index, 'fanout': fanout, 'remap': remap, 'aggregate': aggregate,
             'partition': partition, 'recency': recency, 'unbiased': unbiased,
             'delivery': delivery}
REVISION_CHECKS = {'asof': as_of_features, 'revisions': revision_isolation, 'atomic': revision_rejection,
                   'paging': keep_page_snapshot, 'tombstone': feature_tombstone}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Replay temporal graph sampling and revision visibility checks')
    registry = WORKFLOWS | REVISION_CHECKS
    parser.add_argument('workflow', nargs='?', default='all', choices=['all', 'ledger', *registry])
    request = parser.parse_args().workflow
    if request == 'all':
        selected = tuple(registry)
    elif request == 'ledger':
        selected = tuple(REVISION_CHECKS)
    else:
        selected = (request,)
    replayed = {}
    for label in selected:
        replayed[label] = registry[label]()
    print(json.dumps({'python': platform.python_version(), 'system': platform.system(),
                      'machine': platform.machine(), 'workflows': replayed}, sort_keys=True))
