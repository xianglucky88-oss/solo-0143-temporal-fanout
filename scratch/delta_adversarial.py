"""Adversarial edge/feature correction cases."""
import sys
sys.path.insert(0, '/workspace')

from temporalfanout import (Context, Edge, EdgeUpdate, FeatureUpdate, Fanouts,
                            TemporalLedger, freeze_query, build_correction,
                            IncrementalQuery, run_direct)
from temporalfanout.delta import _events_for_root


def exact(a, b):
    return a == b


def test_edge_insertion_and_replacement():
    ledger = TemporalLedger([10, 20, 30, 40], feature_width=1, retain=8)
    r1 = ledger.commit(
        expected=0,
        edges=[EdgeUpdate('a', Edge(10, 20, 1)), EdgeUpdate('b', Edge(10, 30, 2))],
        features=[FeatureUpdate(n, 0, (float(n),)) for n in (10, 20, 30, 40)])
    roots = [Context(10, 9), Context(10, 9)]
    fanouts = Fanouts((2, 1))
    frozen = freeze_query(r1, roots, fanouts, seed=5)
    # insert a third candidate and replace an existing edge
    r2 = ledger.commit(expected=1, edges=[EdgeUpdate('c', Edge(10, 40, 1)),
                                          EdgeUpdate('a', Edge(10, 40, 1))])
    pkg = build_correction(r1, r2, adjacency_payload=True, feature_payload=True)
    inc = IncrementalQuery(frozen, pkg)
    assert all(s == 'edge_corrected' for s in inc.statuses)
    direct_sampled, direct = run_direct(r2, roots, fanouts, seed=5)
    deltas = inc.read()
    for d, want in zip(deltas, direct):
        assert exact(d.vector, want), (d.vector, want)
    direct_events = [_events_for_root(direct_sampled, local) for local in direct_sampled.root_ids]
    assert [d.hop_events for d in deltas] == direct_events
    assert 'a' in deltas[0].hop_events[0] and 'c' in deltas[0].hop_events[0]
    print('OK insertion + replacement: exact vectors and hop events match direct')


def test_zero_fanout():
    ledger = TemporalLedger([10, 20], feature_width=2, retain=8)
    r1 = ledger.commit(expected=0, edges=[EdgeUpdate('a', Edge(10, 20, 1))],
                       features=[FeatureUpdate(10, 0, (1., 2.)), FeatureUpdate(20, 0, (3., 4.))])
    roots = [Context(10, 5), Context(20, 5)]
    fanouts = Fanouts((0, 0))
    frozen = freeze_query(r1, roots, fanouts, seed=1)
    # a retraction in the candidate window is manifest-visible even at zero budget
    r2 = ledger.commit(expected=1, edges=[EdgeUpdate('a', None)])
    pkg = build_correction(r1, r2, adjacency_payload=True)
    inc = IncrementalQuery(frozen, pkg)
    assert inc.statuses == ('edge_corrected', 'unchanged'), inc.statuses
    # resolving still yields empty hops and the self-feature vectors
    deltas = inc.read()
    assert all(d.hop_events == ((), ()) for d in deltas)
    direct_sampled, direct = run_direct(r2, roots, fanouts, seed=1)
    assert [d.vector for d in deltas] == list(direct)
    # and the genuinely unaffected root needs no payload at all
    pkg_none = build_correction(r1, r2)
    only_second = IncrementalQuery(frozen, pkg_none).read([1])
    assert only_second[0].status == 'unchanged'
    assert only_second[0].vector == frozen.records[1].vector
    print('OK zero fanout: empty hops preserved, unaffected root needs no payload')


def test_feature_tombstone_propagates_like_direct():
    ledger = TemporalLedger([10, 20, 30], feature_width=1, retain=8)
    r1 = ledger.commit(expected=0,
                       edges=[EdgeUpdate('a', Edge(10, 20, 2)), EdgeUpdate('b', Edge(20, 30, 1))],
                       features=[FeatureUpdate(10, 0, (1.,)), FeatureUpdate(20, 0, (3.,)),
                                 FeatureUpdate(30, 0, (5.,))])
    roots = [Context(10, 5)]
    fanouts = Fanouts((2, 1))
    frozen = freeze_query(r1, roots, fanouts, seed=2)
    r2 = ledger.commit(expected=1, features=[FeatureUpdate(20, 1, None)])
    pkg = build_correction(r1, r2, adjacency_payload=True, feature_payload=True)
    inc = IncrementalQuery(frozen, pkg)
    assert inc.statuses == ('feature_corrected',)
    # direct query rejects the missing feature; incremental must fail identically
    try:
        run_direct(r2, roots, fanouts, seed=2)
    except ValueError:
        direct_raised = True
    else:
        direct_raised = False
    try:
        inc.read()
    except ValueError:
        inc_raised = True
    else:
        inc_raised = False
    assert direct_raised and inc_raised
    print('OK feature tombstone: incremental fails exactly like direct query')


def test_new_effective_tick_changes_selection():
    ledger = TemporalLedger([10, 20], feature_width=1, retain=8)
    r1 = ledger.commit(expected=0, edges=[EdgeUpdate('a', Edge(10, 20, 2))],
                       features=[FeatureUpdate(10, 0, (1.,)), FeatureUpdate(20, 0, (3.,))])
    roots = [Context(10, 8)]
    fanouts = Fanouts((1,))
    frozen = freeze_query(r1, roots, fanouts, seed=4)
    # later feature version for node 20, selected by the cutoff-2 neighbor context
    r2 = ledger.commit(expected=1, features=[FeatureUpdate(20, 1, (9.,))])
    pkg_no_payload = build_correction(r1, r2)
    inc = IncrementalQuery(frozen, pkg_no_payload)
    assert inc.statuses == ('feature_corrected',)  # classified from manifest alone
    try:
        inc.read()
    except ValueError as exc:
        assert 'feature' in str(exc)
    pkg = build_correction(r1, r2, feature_payload=True)
    _, direct = run_direct(r2, roots, fanouts, seed=4)
    deltas = IncrementalQuery(frozen, pkg).read()
    assert deltas[0].vector == direct[0]

    # a new tick above every cutoff changes nothing and needs no payload
    ledger_b = TemporalLedger([10, 20], feature_width=1, retain=8)
    b1 = ledger_b.commit(expected=0, edges=[EdgeUpdate('a', Edge(10, 20, 2))],
                         features=[FeatureUpdate(10, 0, (1.,)), FeatureUpdate(20, 0, (3.,))])
    b2 = ledger_b.commit(expected=1, features=[FeatureUpdate(20, 9, (42.,))])
    frozen_b = freeze_query(b1, roots, fanouts, seed=4)
    inc3 = IncrementalQuery(frozen_b, build_correction(b1, b2))
    assert inc3.statuses == ('unchanged',), inc3.statuses
    assert inc3.read()[0].vector == frozen_b.records[0].vector
    print('OK new effective tick detected manifest-only; invisible tick leaves root unchanged')


def test_stale_base_rejection():
    ledger = TemporalLedger([10, 20], feature_width=1, retain=8)
    r1 = ledger.commit(expected=0, edges=[EdgeUpdate('a', Edge(10, 20, 1))],
                       features=[FeatureUpdate(10, 0, (1.,)), FeatureUpdate(20, 0, (2.,))])
    r2 = ledger.commit(expected=1, edges=[EdgeUpdate('a', None)])
    r3 = ledger.commit(expected=2, edges=[EdgeUpdate('d', Edge(10, 20, 1))])
    frozen = freeze_query(r1, [Context(10, 5)], Fanouts((1,)), seed=0)
    pkg = build_correction(r2, r3, adjacency_payload=True)
    try:
        IncrementalQuery(frozen, pkg)
    except ValueError as exc:
        assert 'not based on the frozen revision' in str(exc)
    else:
        raise AssertionError('package based on a different revision must be rejected')
    print('OK package/frozen revision mismatch rejected')


if __name__ == '__main__':
    test_edge_insertion_and_replacement()
    test_zero_fanout()
    test_feature_tombstone_propagates_like_direct()
    test_new_effective_tick_changes_selection()
    test_stale_base_rejection()
    print('\nALL ADVERSARIAL CHECKS PASSED')
