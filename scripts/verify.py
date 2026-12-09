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


# ---------------------------------------------------------------------------
# Federated workflows: history stays on the owning sites, roots ship one by one
# ---------------------------------------------------------------------------

FED_NODES = (10, 20, 30, 40, 50, 60)
FED_EDGES = (Edge(10, 30, 5), Edge(10, 20, 1), Edge(20, 40, 0), Edge(10, 20, 3),
             Edge(20, 30, 2), Edge(30, 40, 4), Edge(10, 40, 8), Edge(40, 60, 7),
             Edge(60, 20, 6), Edge(30, 10, 3))
FED_FEATURES = {10: (2., 0.), 20: (0., 2.), 30: (4., 2.), 40: (2., 4.), 50: (1., 3.), 60: (5., 1.)}
OWNERSHIP = {'alpha': (10, 50), 'beta': (20,), 'gamma': (30, 40, 60)}


def federated_sites(*, horizon=20):
    from temporalfanout import DataSite, EdgeUpdate, FeatureUpdate

    sites = []
    for site_id, owned in OWNERSHIP.items():
        site = DataSite(site_id, owned, FED_NODES, feature_width=2, min_tick=-1, initial_horizon=horizon)
        site_edges = [edge for edge in FED_EDGES if edge.source in owned]
        site.commit(expected=0, as_of=9,
                    edges=[EdgeUpdate(f'{site_id}-{index}', edge) for index, edge in enumerate(site_edges)],
                    features=[FeatureUpdate(node, -1, FED_FEATURES[node]) for node in owned])
        sites.append(site)
    return sites


def federated_parity():
    from temporalfanout import BatchLoader, Federation, Sampler

    federation = Federation(federated_sites())
    roots = [Context(10, 9), Context(10, 5), Context(50, 1), Context(20, 7), Context(10, 9)]
    worst = 0.0
    cases = []
    for fanouts, seed in ((Fanouts((2, 1)), 4), (Fanouts((8, 8)), 17),
                          (Fanouts((3, 2, 2)), 0), (Fanouts((1, 1)), 99)):
        fed = federation.loader(fanouts, seed=seed).run_all(roots, batch_size=2)
        graph, features = federation.merged_baseline()
        merged = [vector for batch in BatchLoader(Sampler(graph, fanouts, seed), features).run(roots, 3)
                  for vector in batch.vectors]
        assert [result.root for result in fed] == roots
        for result, vector in zip(fed, merged, strict=True):
            assert result.available and result.root in roots
            gap = max(abs(a - b) for a, b in zip(result.vector, vector, strict=True))
            worst = max(worst, gap)
        cases.append({'fanouts': fanouts.sizes, 'seed': seed})
    assert worst <= 1e-10
    return {'cases': cases, 'max_component_abs_error': worst, 'tolerance': 1e-10}


def federated_cross_site():
    from temporalfanout import Federation

    federation = Federation(federated_sites())
    # 10(alpha) -> 20(beta) -> 40(gamma) -> 60(gamma), plus 10 -> 30(gamma) -> 10(alpha).
    roots = [Context(10, 9), Context(10, 6)]
    results = federation.loader(Fanouts((8, 8, 8)), seed=3).run_all(roots, 4)
    assert all(result.available for result in results)
    distinct = {result.root: result.vector for result in results}
    assert len(distinct) == 2 and distinct[roots[0]] != distinct[roots[1]]
    repeated = federation.loader(Fanouts((2, 2)), seed=3).run_all(
        [Context(10, 9), Context(10, 9)], 2)
    assert repeated[0].vector == repeated[1].vector
    sites = sorted({result.site for result in results})
    return {'cross_site_hops': 3, 'distinct_cutoff_vectors': True,
            'duplicate_root_vectors_match': True, 'root_home_sites': sites}


def federated_offline():
    from temporalfanout import DataSite, EdgeUpdate, FeatureUpdate, Federation

    federation = Federation(federated_sites())
    roots = [Context(10, 9), Context(50, 1), Context(20, 5)]
    federation.set_online('beta', False)
    degraded = federation.loader(Fanouts((2, 2)), seed=7).run_all(roots, 2)
    status = [(result.root.node, result.available, result.kind) for result in degraded]
    assert status == [(10, False, 'SiteOffline'), (50, True, 'ok'), (20, False, 'SiteOffline')]
    assert degraded[1].vector == (1.0, 3.0)
    federation.set_online('beta', True)
    recovered = federation.loader(Fanouts((2, 2)), seed=7).run_all(roots, 2)
    assert all(result.available for result in recovered)
    assert recovered[1].vector == degraded[1].vector
    # A site that is online but holds no feature version for a window only
    # fails the root whose context reaches that window.
    sparse = DataSite('sparse', (70,), (70,), feature_width=1, min_tick=0, initial_horizon=10)
    sparse.commit(expected=0, as_of=9,
                  edges=[EdgeUpdate('s0', Edge(70, 70, 6))],
                  features=[FeatureUpdate(70, 6, (8.,))])
    missing = Federation([sparse]).loader(Fanouts((1,)), seed=0).run_all(
        [Context(70, 7)], 1)
    # Root (70, 7) can read the tick-6 feature itself, but the hop creates
    # context (70, 6) whose strict window contains no feature version.
    assert (not missing[0].available) and missing[0].kind == 'MissingFeature'
    alone = Federation([sparse]).loader(Fanouts((0,)), seed=0).run_all([Context(70, 7)], 1)
    assert alone[0].available and alone[0].vector == (8.,)
    return {'unavailable_roots': [result.root.node for result in degraded if not result.available],
            'delivered_despite_outage': [result.root.node for result in degraded if result.available],
            'recovered_after_reconnect': True,
            'missing_feature_kind': missing[0].kind}


def federated_versions():
    from temporalfanout import (BatchLoader, DataSite, EdgeUpdate, Federation,
                                FeatureUpdate, Sampler)

    sites = federated_sites()
    beta = next(site for site in sites if site.site_id == 'beta')
    # Revision 1 changes an edge and a feature, with a narrower guaranteed horizon.
    narrow = DataSite('beta-narrow', (20,), FED_NODES, feature_width=2, min_tick=-1, initial_horizon=3)
    narrow.commit(expected=0, as_of=2,
                  edges=[EdgeUpdate('beta-narrow-0', Edge(20, 40, 0)), EdgeUpdate('beta-narrow-1', Edge(20, 30, 2))],
                  features=[FeatureUpdate(20, -1, (0., 2.))])
    beta.commit(expected=1, as_of=9, edges=[EdgeUpdate('beta-2', Edge(20, 30, 1))],
                features=[FeatureUpdate(20, 5, (9., 9.))])
    catalog = beta.catalog
    assert catalog.revisions() == (0, 1, 2)
    assert catalog.coverage_for(2).horizon >= 10
    pinned_zero = Federation(sites, selection={'beta': 1}).loader(Fanouts((2, 2)), seed=5)
    pinned_one = Federation(sites, selection={'beta': 2}).loader(Fanouts((2, 2)), seed=5)
    root = [Context(20, 9)]
    old_vector = pinned_zero.run_all(root, 1)[0].vector
    new_vector = pinned_one.run_all(root, 1)[0].vector
    assert old_vector != new_vector
    gap = Federation([narrow]).loader(Fanouts((1,)), seed=1).run_all([Context(20, 5)], 1)[0]
    assert (not gap.available) and gap.kind == 'HistoryUnavailable'
    with TestCase().assertRaises(Exception):
        Federation(sites, selection={'beta': 99})
    return {'published_revisions': catalog.revisions(),
            'pinned_vectors_differ': True, 'horizon_gap_kind': gap.kind,
            'unknown_revision_rejected': True}


def federated_partition():
    from temporalfanout import Federation

    federation = Federation(federated_sites())
    roots = [Context(10, 9), Context(50, 1), Context(20, 7), Context(10, 5), Context(30, 8)]
    loader = federation.loader(Fanouts((2, 1)), seed=11)
    by_size = {size: loader.run_all(roots, size) for size in (1, 2, 5)}
    reference = [result.vector for result in by_size[1]]
    assert all([result.vector for result in by_size[size]] == reference for size in (2, 5))
    assert list(loader.run([], 2)) == []
    with TestCase().assertRaises(ValueError):
        list(loader.run(roots, 0))
    return {'batch_sizes': [1, 2, 5], 'same_root_vectors': True, 'root_order_preserved': True}


WORKFLOWS = {'index': index, 'fanout': fanout, 'remap': remap, 'aggregate': aggregate, 'partition': partition}
REVISION_CHECKS = {'asof': as_of_features, 'revisions': revision_isolation, 'atomic': revision_rejection,
                   'paging': keep_page_snapshot, 'tombstone': feature_tombstone}
FEDERATION_CHECKS = {'fed_parity': federated_parity, 'fed_crosssite': federated_cross_site,
                     'fed_offline': federated_offline, 'fed_versions': federated_versions,
                     'fed_partition': federated_partition}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Replay temporal graph sampling and revision visibility checks')
    registry = WORKFLOWS | REVISION_CHECKS | FEDERATION_CHECKS
    parser.add_argument('workflow', nargs='?', default='all',
                        choices=['all', 'ledger', 'federation', *registry])
    request = parser.parse_args().workflow
    if request == 'all':
        selected = tuple(registry)
    elif request == 'ledger':
        selected = tuple(REVISION_CHECKS)
    elif request == 'federation':
        selected = tuple(FEDERATION_CHECKS)
    else:
        selected = (request,)
    replayed = {}
    for label in selected:
        replayed[label] = registry[label]()
    print(json.dumps({'python': platform.python_version(), 'system': platform.system(),
                      'machine': platform.machine(), 'workflows': replayed}, sort_keys=True))
