"""Randomized differential check for temporalfanout.first_edge.

Runs many small random scenarios through the public delivery API and compares
against an independent naive oracle.  Also cross-checks the TemporalLedger
RevisionView path against the raw FirstEdgeRevision path and verifies that
shuffling node/edge order does not change aligned results.

Run: python3 -B -m scripts.fuzz_first_edge
"""

import random

from temporalfanout import Edge, EdgeUpdate, FeatureUpdate, TemporalLedger, deliver_first_edge_batch
from temporalfanout.first_edge import (
    NEGATIVE, NEGATIVE_POOL, POSITIVE, UNSUPERVISED, UNOBSERVED,
    FirstEdgeRevision,
)


def oracle(nodes, source, cutoff, window, watermark, seed, requested,
           p_edges, l_edges, p_features):
    end = cutoff + window
    pre = {e.neighbor for e in p_edges if e.source == source and e.time < cutoff}
    candidates = sorted(n for n in nodes if n != source and n not in pre)

    def vec(node):
        stamps = [(t, v) for (n, t), v in p_features.items() if n == node and t < cutoff]
        t, v = max(stamps, key=lambda item: item[0])
        return tuple(float(x) for x in v)

    late, first = {}, {}
    for e in l_edges:
        if e.source != source:
            continue
        if e.time < cutoff:
            late[e.neighbor] = min(late.get(e.neighbor, e.time), e.time)
        elif cutoff <= e.time < end:
            first[e.neighbor] = min(first.get(e.neighbor, e.time), e.time)

    covered = watermark >= end
    status = {}
    pool = []
    vectors = {}
    for n in candidates:
        vectors[n] = vec(n)
        if n in late:
            status[n] = UNSUPERVISED
        elif covered and n in first:
            status[n] = POSITIVE
        elif covered:
            status[n] = NEGATIVE_POOL
            pool.append(n)
        elif n in first:
            status[n] = POSITIVE
        else:
            status[n] = UNOBSERVED

    if requested is None:
        k = len(pool)
    else:
        k = min(requested, len(pool))
    chosen = set()
    if k:
        chosen = set(random.Random(seed).sample(tuple(pool), k))
    p = k / len(pool) if pool else 0.0
    for n in chosen:
        status[n] = NEGATIVE
    return candidates, vectors, status, pool, chosen, p, covered


def run_case(rng, case_index):
    n_nodes = rng.randint(2, 9)
    nodes = tuple(range(1, n_nodes + 1))
    source = rng.choice(nodes)
    cutoff = rng.randint(2, 12)
    window = rng.randint(0, 6)
    end = cutoff + window
    watermark = rng.choice([end - 2, end - 1, end, end + 1, end + rng.randint(0, 5),
                            cutoff, cutoff + rng.randint(0, max(0, window - 1))])
    seed = rng.randint(0, 10_000)
    requested = rng.choice([None, None, 0, 1, 2, 3, n_nodes, rng.randint(0, 5)])

    p_edges, l_edges = [], []
    for _ in range(rng.randint(0, 14)):
        s = rng.choice(nodes)
        d = rng.choice(nodes)
        t = rng.randint(0, end + 3)
        p_edges.append(Edge(s, d, t))
    for _ in range(rng.randint(0, 16)):
        s = rng.choice(nodes)
        d = rng.choice(nodes)
        t = rng.randint(0, end + 3)
        l_edges.append(Edge(s, d, t))

    # Versioned features: a baseline at 0 plus a few stamps around the cutoff.
    p_features = {}
    for n in nodes:
        p_features[(n, 0)] = (float(n) * 0.1, 0.5 + n * 0.01)
    for n in nodes:
        for t in (max(0, cutoff - 1), cutoff, cutoff + 1):
            if rng.random() < 0.35:
                p_features[(n, t)] = (float(n) + t, float(t))

    pred_rev = FirstEdgeRevision(nodes=nodes, edges=tuple(p_edges), features=dict(p_features))
    label_rev = FirstEdgeRevision(nodes=nodes, edges=tuple(l_edges))

    batch = deliver_first_edge_batch(
        pred_rev, label_rev, source, cutoff, window, watermark,
        seed=seed, negative_count=requested)

    exp_cand, exp_vec, exp_status, exp_pool, exp_chosen, exp_p, exp_covered = oracle(
        nodes, source, cutoff, window, watermark, seed, requested,
        p_edges, l_edges, p_features)

    assert batch.candidate_nodes == tuple(exp_cand), case_index
    assert batch.coverage_complete is exp_covered
    assert abs(batch.inclusion_probability - exp_p) <= 1e-10, (case_index, batch.inclusion_probability, exp_p)
    assert batch.negative_candidate_count == len(exp_pool), case_index
    assert set(batch.negative_nodes) == exp_chosen, (case_index, batch.negative_nodes, exp_chosen)
    assert batch.negative_count == len(exp_chosen)

    exp_source_vec = oracle_vector_raw(p_features, source, cutoff)
    assert len(batch.source_vector) == len(exp_source_vec)
    for a, e in zip(batch.source_vector, exp_source_vec):
        assert abs(a - e) <= 1e-10, (case_index, 'source', a, e)
    for row in batch.candidates:
        assert row.status == exp_status[row.node], (case_index, row.node, row.status, exp_status[row.node])
        for a, e in zip(row.vector, exp_vec[row.node]):
            assert abs(a - e) <= 1e-10, (case_index, row.node, a, e)
        if row.status == NEGATIVE:
            assert row.included and row.label == 0
        if row.status == POSITIVE:
            assert row.included and row.label == 1
        if row.status in (UNSUPERVISED, UNOBSERVED):
            assert not row.included and row.label is None

    # Order invariance: shuffled node order and edge order must align identically.
    shuffled_nodes = list(nodes)
    rng.shuffle(shuffled_nodes)
    shuffled_p = list(p_edges)
    rng.shuffle(shuffled_p)
    shuffled_l = list(l_edges)
    rng.shuffle(shuffled_l)
    batch_shuf = deliver_first_edge_batch(
        FirstEdgeRevision(nodes=tuple(shuffled_nodes), edges=tuple(shuffled_p),
                          features=dict(p_features)),
        FirstEdgeRevision(nodes=tuple(shuffled_nodes), edges=tuple(shuffled_l)),
        source, cutoff, window, watermark, seed=seed, negative_count=requested)
    assert batch_shuf.candidate_nodes == batch.candidate_nodes
    assert batch_shuf.candidate_vectors == batch.candidate_vectors
    assert batch_shuf.negative_nodes == batch.negative_nodes
    assert batch_shuf.positive_nodes == batch.positive_nodes
    assert batch_shuf.unsupervised_nodes == batch.unsupervised_nodes

    # Ledger RevisionView path must agree with the raw bundle path.
    pred_ledger = TemporalLedger(nodes, feature_width=2, retain=64)
    p_updates = [FeatureUpdate(n, t, vec) for (n, t), vec in p_features.items()]
    p_events = [EdgeUpdate(f'p{i}', e) for i, e in enumerate(p_edges)]
    pred_view = pred_ledger.commit(expected=0, edges=p_events, features=p_updates)
    label_ledger = TemporalLedger(nodes, feature_width=2, retain=64)
    l_events = [EdgeUpdate(f'l{i}', e) for i, e in enumerate(l_edges)]
    label_view = label_ledger.commit(expected=0, edges=l_events,
                                     features=[FeatureUpdate(n, 0, (1.0, 2.0)) for n in nodes])
    batch_ledger = deliver_first_edge_batch(
        pred_view, label_view, source, cutoff, window, watermark,
        seed=seed, negative_count=requested)
    assert batch_ledger.candidate_nodes == batch.candidate_nodes, case_index
    assert batch_ledger.candidate_vectors == batch.candidate_vectors, case_index
    assert batch_ledger.negative_nodes == batch.negative_nodes, case_index
    assert batch_ledger.positive_nodes == batch.positive_nodes, case_index
    assert batch_ledger.unsupervised_nodes == batch.unsupervised_nodes, case_index
    assert abs(batch_ledger.inclusion_probability - batch.inclusion_probability) <= 1e-10


def oracle_vector_raw(p_features, node, cutoff):
    stamps = [(t, v) for (n, t), v in p_features.items() if n == node and t < cutoff]
    t, v = max(stamps, key=lambda item: item[0])
    return tuple(float(x) for x in v)


def main():
    rng = random.Random(20261208)
    cases = 400
    for i in range(cases):
        run_case(rng, i)
    print(f'fuzz_first_edge: {cases} random cases matched independent oracle '
          f'(vectors/probability tol=1e-10, order and ledger paths aligned)')


if __name__ == '__main__':
    main()
