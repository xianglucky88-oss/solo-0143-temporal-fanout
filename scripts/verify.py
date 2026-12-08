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


def attention():
    from scripts.verify_attention import run_checks

    return run_checks()


WORKFLOWS = {'index': index, 'fanout': fanout, 'remap': remap, 'aggregate': aggregate,
             'partition': partition, 'attention': attention}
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
