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


def incremental_correction():
    from dataclasses import replace
    from time import process_time

    from temporalfanout import (EdgeUpdate, FeatureUpdate, MeteredFeatures,
                                MeteredGraph, ReadMeter, TemporalLedger,
                                build_correction, freeze_query, run_direct)
    from temporalfanout.delta import IncrementalQuery, _events_for_root

    ledger = TemporalLedger([10, 20, 30, 40, 50], feature_width=2, retain=8)
    first = ledger.commit(
        expected=0,
        edges=[EdgeUpdate('e1', Edge(10, 20, 1)), EdgeUpdate('e2', Edge(10, 30, 2)),
               EdgeUpdate('e3', Edge(20, 40, 3)), EdgeUpdate('e4', Edge(30, 40, 4)),
               EdgeUpdate('e5', Edge(10, 50, 5))],
        features=[FeatureUpdate(node, 0, (float(node), float(node) + 1.0))
                  for node in (10, 20, 30, 40, 50)])
    roots = [Context(10, 6), Context(20, 5), Context(30, 5), Context(10, 6),
             Context(50, 9), Context(20, 5)]
    fanouts = Fanouts((2, 1))
    frozen = freeze_query(first, roots, fanouts, seed=7)
    _, direct_before = run_direct(first, roots, fanouts, seed=7)
    assert tuple(record.vector for record in frozen.records) == direct_before
    # duplicate roots keep their request positions and local semantics
    assert frozen.records[0].vector == frozen.records[3].vector
    assert frozen.records[1].vector == frozen.records[5].vector

    second = ledger.commit(expected=1,
                           edges=[EdgeUpdate('e1', None), EdgeUpdate('e6', Edge(10, 40, 1))],
                           features=[FeatureUpdate(30, 0, (7.0, 7.0))])
    full_package = build_correction(first, second, adjacency_payload=True,
                                    feature_payload=True)
    query = IncrementalQuery(frozen, full_package)
    direct_sampled, direct_after = run_direct(second, roots, fanouts, seed=7)
    deltas = query.read()
    assert [delta.position for delta in deltas] == list(range(len(roots)))
    for delta, want in zip(deltas, direct_after):
        assert all(abs(a - b) <= 1e-10 for a, b in zip(delta.vector, want, strict=True))
    direct_events = [_events_for_root(direct_sampled, local)
                     for local in direct_sampled.root_ids]
    assert [delta.hop_events for delta in deltas] == direct_events
    for delta in deltas:  # the retracted sampled edge never comes back
        assert all('e1' not in hop for hop in delta.hop_events)

    # feature-only package without adjacency payload still completes
    feature_ledger, feature_first = graph_revisions()
    feature_roots = [Context(10, 4), Context(10, 5)]
    feature_frozen = freeze_query(feature_first, feature_roots, Fanouts((1,)), seed=0)
    feature_second = feature_ledger.commit(expected=1,
                                           features=[FeatureUpdate(10, 0, (7.,))])
    feature_package = build_correction(feature_first, feature_second,
                                       feature_payload=True)
    assert not feature_package.has_adjacency_payload
    feature_deltas = IncrementalQuery(feature_frozen, feature_package).read()
    _, feature_direct = run_direct(feature_second, feature_roots, Fanouts((1,)), seed=0)
    assert all(abs(a - b) <= 1e-10 for delta, want in zip(feature_deltas, feature_direct)
               for a, b in zip(delta.vector, want, strict=True))

    # manifest-only package: an invisible correction leaves roots resolvable with
    # no adjacency or feature payload at all
    invisible = ledger.commit(expected=2, edges=[EdgeUpdate('late', Edge(40, 50, 8))])
    invisible_package = build_correction(second, invisible)
    refrozen = freeze_query(second, roots, fanouts, seed=7)
    invisible_query = IncrementalQuery(refrozen, invisible_package)
    unaffected = [position for position, status in enumerate(invisible_query.statuses)
                  if status == 'unchanged']
    assert unaffected
    originals = {record.root: record.vector for record in refrozen.records}
    for delta in invisible_query.read(unaffected):
        assert delta.vector == originals[delta.root]

    # missing adjacency/feature payloads are rejected rather than silently wrong
    bare = build_correction(first, second)
    with TestCase().assertRaises(ValueError):
        IncrementalQuery(frozen, bare).read()
    feature_bare = build_correction(feature_first, feature_second)
    with TestCase().assertRaises(ValueError):
        IncrementalQuery(feature_frozen, feature_bare).read()

    # old revision remains independently readable after the new one is published
    _, old_reread = run_direct(first, roots, fanouts, seed=7)
    assert old_reread == direct_before

    # re-batching and reordering keep position-aligned results
    split_vectors = []
    for start in range(0, len(roots), 2):
        sub = freeze_query(first, roots[start:start + 2], fanouts, seed=7)
        split_vectors.extend(
            delta.vector for delta in
            IncrementalQuery(sub, build_correction(first, second,
                                                   adjacency_payload=True,
                                                   feature_payload=True)).read())
    for delta, vector in zip(deltas, split_vectors):
        assert all(abs(a - b) <= 1e-10 for a, b in zip(delta.vector, vector, strict=True))

    # actual byte and CPU cost: wide batch with only a few affected roots
    wide_nodes = list(range(100, 160))
    wide_ledger = TemporalLedger(wide_nodes, feature_width=4, retain=8)
    wide_edges = [EdgeUpdate(f'ev-{source}-{k}', Edge(source, source + 1 + k, t))
                  for source in range(100, 150) for k, t in enumerate((1, 2, 3))]
    wide_features = [FeatureUpdate(node, 0, tuple(float(node + k) for k in range(4)))
                     for node in wide_nodes]
    wide_first = wide_ledger.commit(expected=0, edges=wide_edges, features=wide_features)
    wide_roots = [Context(100 + (i % 50), 10 - (i % 9)) for i in range(64)]
    wide_frozen = freeze_query(wide_first, wide_roots, fanouts, seed=11)
    wide_second = wide_ledger.commit(
        expected=1, edges=[EdgeUpdate('ev-100-0', None)],
        features=[FeatureUpdate(100, 0, (0.5, 0.5, 0.5, 0.5))])
    direct_meter, direct_cpu = ReadMeter(), []
    for _ in range(5):
        meter = ReadMeter()
        start = process_time()
        run_direct(wide_second, wide_roots, fanouts, seed=11, meter=meter)
        direct_cpu.append(process_time() - start)
        direct_meter = meter
    inc_meter, inc_cpu = ReadMeter(), []
    for _ in range(5):
        meter = ReadMeter()
        metered_package = replace(
            build_correction(wide_first, wide_second, adjacency_payload=True,
                             feature_payload=True),
            adjacency_graph=MeteredGraph(wide_second.graph, meter),
            feature_history=MeteredFeatures(wide_second.features, meter))
        start = process_time()
        IncrementalQuery(wide_frozen, metered_package).read()
        inc_cpu.append(process_time() - start)
        inc_meter = meter
    affected = sum(status != 'unchanged'
                   for status in IncrementalQuery(
                       wide_frozen, build_correction(wide_first, wide_second,
                                                     adjacency_payload=True,
                                                     feature_payload=True)).statuses)
    assert inc_meter.bytes_read < direct_meter.bytes_read
    assert min(inc_cpu) < min(direct_cpu)
    return {
        'statuses': list(query.statuses),
        'vectors_match_direct': True,
        'hop_events_match_direct': True,
        'feature_only_without_adjacency': True,
        'invisible_correction_unaffected_positions': unaffected,
        'payload_gaps_rejected': True,
        'old_revision_stable': True,
        'rebatch_invariant': True,
        'affected_roots': affected,
        'direct_bytes': direct_meter.bytes_read,
        'incremental_bytes': inc_meter.bytes_read,
        'byte_ratio': round(inc_meter.bytes_read / direct_meter.bytes_read, 6),
        'cpu_ratio': round(min(inc_cpu) / min(direct_cpu), 6),
    }


WORKFLOWS = {'index': index, 'fanout': fanout, 'remap': remap, 'aggregate': aggregate, 'partition': partition}
REVISION_CHECKS = {'asof': as_of_features, 'revisions': revision_isolation, 'atomic': revision_rejection,
                   'paging': keep_page_snapshot, 'tombstone': feature_tombstone,
                   'incremental': incremental_correction}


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
