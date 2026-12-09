"""Exploratory validation of cross-revision incremental queries (not shipped)."""
import sys
from math import isclose

sys.path.insert(0, '/workspace')

from temporalfanout import (Context, Edge, EdgeUpdate, FeatureUpdate, Fanouts,
                            TemporalLedger, freeze_query, build_correction,
                            IncrementalQuery, run_direct, ReadMeter, MeteredGraph,
                            MeteredFeatures, Sampler, embed)


def close(a, b, tol=1e-10):
    return all(isclose(x, y, abs_tol=tol) for pair in zip(a, b) for x, y in [pair])


def build_scenario():
    # Nodes 10..50, several edge events so retractions/corrections are selective.
    ledger = TemporalLedger([10, 20, 30, 40, 50], feature_width=2, retain=8)
    r1 = ledger.commit(
        expected=0,
        edges=[EdgeUpdate('e1', Edge(10, 20, 1)), EdgeUpdate('e2', Edge(10, 30, 2)),
               EdgeUpdate('e3', Edge(20, 40, 3)), EdgeUpdate('e4', Edge(30, 40, 4)),
               EdgeUpdate('e5', Edge(10, 50, 5))],
        features=[FeatureUpdate(n, 0, (float(n), float(n) + 1.0))
                  for n in (10, 20, 30, 40, 50)])
    roots = [Context(10, 6), Context(20, 5), Context(30, 5), Context(10, 6),
             Context(50, 9), Context(20, 5)]
    return ledger, r1, roots


def test_frozen_matches_direct():
    ledger, r1, roots = build_scenario()
    fanouts = Fanouts((2, 1))
    frozen = freeze_query(r1, roots, fanouts, seed=7)
    _, direct = run_direct(r1, roots, fanouts, seed=7)
    got = tuple(rec.vector for rec in frozen.records)
    assert got == direct, (got, direct)
    # duplicate root keeps its request position and shares the local semantics
    assert frozen.records[0].vector == frozen.records[3].vector
    assert frozen.records[1].vector == frozen.records[5].vector
    print('OK frozen equals direct; duplicate positions preserved')


def test_edge_retraction_events_and_vectors():
    ledger, r1, roots = build_scenario()
    fanouts = Fanouts((2, 1))
    frozen = freeze_query(r1, roots, fanouts, seed=7)
    r2 = ledger.commit(expected=1, edges=[EdgeUpdate('e1', None)])
    package = build_correction(r1, r2, adjacency_payload=True, feature_payload=True)
    inc = IncrementalQuery(frozen, package)
    _, direct = run_direct(r2, roots, fanouts, seed=7)
    deltas = inc.read()
    assert [d.position for d in deltas] == list(range(len(roots)))
    for delta, want in zip(deltas, direct):
        assert close(delta.vector, want), (delta, want)
    # the retracted event must disappear from every corrected hop-event listing
    for delta in deltas:
        for hop in delta.hop_events:
            assert 'e1' not in hop
    # events must be identical to a direct fresh query, per hop
    direct_sampled, _ = run_direct(r2, roots, fanouts, seed=7)
    direct_events = []
    from temporalfanout.delta import _events_for_root
    for local in direct_sampled.root_ids:
        direct_events.append(_events_for_root(direct_sampled, local))
    assert [d.hop_events for d in deltas] == direct_events
    print('OK retraction -> corrected events + vectors equal direct new revision')


def test_feature_only_without_adjacency():
    ledger, r1, roots = build_scenario()
    fanouts = Fanouts((2, 1))
    frozen = freeze_query(r1, roots, fanouts, seed=7)
    r2 = ledger.commit(expected=1, features=[FeatureUpdate(10, 0, (99.0, -7.0))])
    package = build_correction(r1, r2, feature_payload=True)  # NO adjacency payload
    assert not package.has_adjacency_payload
    inc = IncrementalQuery(frozen, package)
    statuses = inc.statuses
    assert any(s == 'feature_corrected' for s in statuses)
    assert not any(s == 'edge_corrected' for s in statuses)
    _, direct = run_direct(r2, roots, fanouts, seed=7)
    for delta, want in zip(inc.read(), direct):
        assert close(delta.vector, want)
    print('OK feature-only correction completes without adjacency payload')


def test_unaffected_without_any_payload():
    ledger, r1, roots = build_scenario()
    fanouts = Fanouts((2, 1))
    frozen = freeze_query(r1, roots, fanouts, seed=7)
    # An edge on a source row that no sampled context uses: only the isolated
    # root Context(50,9) can ever see source-50 edges.
    r2 = ledger.commit(expected=1, edges=[EdgeUpdate('hidden', Edge(50, 40, 1))])
    package = build_correction(r1, r2)  # neither payload attached
    inc = IncrementalQuery(frozen, package)
    original = {rec.root: rec.vector for rec in frozen.records}
    # Reading only the unaffected positions must work with no payload at all.
    unaffected = [i for i, s in enumerate(inc.statuses) if s == 'unchanged']
    assert unaffected
    deltas = inc.read(unaffected)
    for delta in deltas:
        assert delta.vector == original[delta.root]
        frozen_record = next(rec for rec in frozen.records if rec.root == delta.root)
        assert delta.hop_events == frozen_record.hop_events
    # Edge-corrected positions cannot be resolved without the adjacency payload.
    try:
        inc.read()
    except ValueError as exc:
        assert 'adjacency' in str(exc)
    else:
        raise AssertionError('edge-corrected root without adjacency must be rejected')
    print('OK unaffected roots return original results with no payloads; statuses =',
          inc.statuses)


def test_invisible_edge_keeps_root_unchanged():
    ledger = TemporalLedger([10, 20, 30], feature_width=1, retain=8)
    r1 = ledger.commit(expected=0,
                       edges=[EdgeUpdate('a', Edge(10, 20, 2))],
                       features=[FeatureUpdate(10, 0, (1.,)), FeatureUpdate(20, 0, (3.,)),
                                 FeatureUpdate(30, 0, (5.,))])
    roots = [Context(10, 3), Context(20, 3)]
    fanouts = Fanouts((1,))
    frozen = freeze_query(r1, roots, fanouts, seed=3)
    # new edge 20->30 at time 5 is NOT before any context cutoff (<=3); no feature change
    r2 = ledger.commit(expected=1, edges=[EdgeUpdate('late', Edge(20, 30, 5))])
    package = build_correction(r1, r2)  # no payloads at all
    inc = IncrementalQuery(frozen, package)
    assert inc.statuses == ('unchanged', 'unchanged'), inc.statuses
    deltas = inc.read()  # must succeed without adjacency/feature payload
    assert all(d.status == 'unchanged' for d in deltas)
    assert [d.vector for d in deltas] == [rec.vector for rec in frozen.records]
    print('OK invisible correction + unchanged feature version -> original without payload')


def test_old_revision_still_reads():
    ledger, r1, roots = build_scenario()
    fanouts = Fanouts((2, 1))
    frozen = freeze_query(r1, roots, fanouts, seed=7)
    r2 = ledger.commit(expected=1, edges=[EdgeUpdate('e1', None)],
                       features=[FeatureUpdate(10, 0, (99., 98.))])
    r3 = ledger.commit(expected=2, edges=[EdgeUpdate('e2', None)])
    old = ledger.snapshot(1)
    _, old_now = run_direct(old, roots, fanouts, seed=7)
    assert [rec.vector for rec in frozen.records] == list(old_now)
    print('OK old revision independently readable after later commits')


def test_rebatch_and_reorder_invariant():
    ledger, r1, roots = build_scenario()
    fanouts = Fanouts((2, 1))
    r2 = ledger.commit(expected=1, edges=[EdgeUpdate('e1', None)],
                       features=[FeatureUpdate(30, 0, (7., 7.))])
    # full frozen batch
    full = freeze_query(r1, roots, fanouts, seed=7)
    pkg = build_correction(r1, r2, adjacency_payload=True, feature_payload=True)
    full_deltas = IncrementalQuery(full, pkg).read()
    # freeze each sub-batch independently (different split), then correct
    split_vectors = []
    for start in range(0, len(roots), 2):
        sub = freeze_query(r1, roots[start:start + 2], fanouts, seed=7)
        sub_pkg = build_correction(r1, r2, adjacency_payload=True, feature_payload=True)
        split_vectors.extend(d.vector for d in IncrementalQuery(sub, sub_pkg).read())
    for delta, vector in zip(full_deltas, split_vectors):
        assert close(delta.vector, vector)
    # reordered request: positions must still align to the request
    order = [3, 0, 5, 1, 4, 2]
    reordered_roots = [roots[i] for i in order]
    refrozen = freeze_query(r1, reordered_roots, fanouts, seed=7)
    re_pkg = build_correction(r1, r2, adjacency_payload=True, feature_payload=True)
    re_deltas = IncrementalQuery(refrozen, re_pkg).read()
    for slot, original_position in enumerate(order):
        assert close(re_deltas[slot].vector, full_deltas[original_position].vector)
        assert re_deltas[slot].position == slot
    print('OK re-batching and reordering preserve position-aligned results')


def test_payload_requirements_enforced():
    ledger, r1, roots = build_scenario()
    fanouts = Fanouts((2, 1))
    frozen = freeze_query(r1, roots, fanouts, seed=7)
    r2_edge = ledger.commit(expected=1, edges=[EdgeUpdate('e1', None)])
    pkg = build_correction(r1, r2_edge)  # no adjacency
    try:
        IncrementalQuery(frozen, pkg).read()
    except ValueError as exc:
        assert 'adjacency' in str(exc)
    else:
        raise AssertionError('edge correction without adjacency must be rejected')

    ledger2, s1, roots2 = build_scenario()
    frozen2 = freeze_query(s1, roots2, fanouts, seed=7)
    r2_feat = ledger2.commit(expected=1, features=[FeatureUpdate(10, 0, (1., 2.))])
    pkg2 = build_correction(s1, r2_feat)  # no feature payload
    try:
        IncrementalQuery(frozen2, pkg2).read()
    except ValueError as exc:
        assert 'feature' in str(exc)
    else:
        raise AssertionError('feature correction without feature payload must be rejected')
    print('OK missing payloads rejected with clear errors')


def test_byte_and_cpu_cost():
    # Wide batch, only a couple of roots affected.
    ledger = TemporalLedger(list(range(100, 160)), feature_width=4, retain=8)
    edges, features = [], [FeatureUpdate(n, 0, tuple(float(n + k) for k in range(4)))
                           for n in range(100, 160)]
    for source in range(100, 150):
        for k, t in enumerate((1, 2, 3)):
            edges.append(EdgeUpdate(f'ev-{source}-{k}', Edge(source, source + 1 + k, t)))
    r1 = ledger.commit(expected=0, edges=edges, features=features)
    roots = [Context(100 + (i % 50), 10 - (i % 9)) for i in range(64)]
    fanouts = Fanouts((3, 2))
    frozen = freeze_query(r1, roots, fanouts, seed=11)
    # correction only affects roots whose closure includes node 100
    r2 = ledger.commit(expected=1, edges=[EdgeUpdate('ev-100-0', None)],
                       features=[FeatureUpdate(100, 0, (0.5, 0.5, 0.5, 0.5))])
    package = build_correction(r1, r2, adjacency_payload=True, feature_payload=True)
    inc = IncrementalQuery(frozen, package)
    affected = sum(s != 'unchanged' for s in inc.statuses)
    assert 0 < affected < len(roots), inc.statuses

    def direct_work(meter):
        return run_direct(r2, roots, fanouts, seed=11, meter=meter)

    def incremental_work(meter):
        # Meter only the NEW reads the incremental path performs; cached frozen
        # leaves and the base graph re-sample for feature roots are local.
        return inc.read()

    from time import process_time
    direct_bytes, inc_bytes = [], []
    direct_cpu, inc_cpu = [], []
    for _ in range(5):
        m = ReadMeter()
        t = process_time(); direct_work(m); direct_cpu.append(process_time() - t)
        direct_bytes.append(m.bytes_read)
        m2 = ReadMeter()
        # attach metered payloads to the package for the incremental path
        pkg = build_correction(r1, r2, adjacency_payload=True, feature_payload=True)
        from dataclasses import replace
        metered_pkg = replace(pkg,
                              adjacency_graph=MeteredGraph(r2.graph, m2),
                              feature_history=MeteredFeatures(r2.features, m2))
        t = process_time(); IncrementalQuery(frozen, metered_pkg).read()
        inc_cpu.append(process_time() - t)
        inc_bytes.append(m2.bytes_read)
    print(f'affected={affected}/{len(roots)}')
    print(f'direct bytes={direct_bytes[-1]} incremental bytes={inc_bytes[-1]} '
          f'ratio={inc_bytes[-1]/direct_bytes[-1]:.3f}')
    print(f'direct cpu(min)={min(direct_cpu):.6f} incremental cpu(min)={min(inc_cpu):.6f} '
          f'ratio={min(inc_cpu)/min(direct_cpu):.3f}')
    assert inc_bytes[-1] < direct_bytes[-1]
    assert min(inc_cpu) < min(direct_cpu)
    print('OK incremental path reads fewer bytes and uses less CPU')


if __name__ == '__main__':
    test_frozen_matches_direct()
    test_edge_retraction_events_and_vectors()
    test_feature_only_without_adjacency()
    test_unaffected_without_any_payload()
    test_invisible_edge_keeps_root_unchanged()
    test_old_revision_still_reads()
    test_rebatch_and_reorder_invariant()
    test_payload_requirements_enforced()
    test_byte_and_cpu_cost()
    print('\nALL DELTA CHECKS PASSED')
