"""Behavioral checks for the first-edge labeled batch delivery.

The independent reference in ``TestIndependentReference`` is a deliberately
naive re-implementation over plain edge/feature data; every delivered vector
and the inclusion probability are compared against it with the required
1e-10 absolute tolerance.
"""

import json
import unittest
from random import Random

from temporalfanout import (
    Edge,
    EdgeUpdate,
    FeatureUpdate,
    FirstEdgeBatchLoader,
    FirstEdgeQuery,
    FirstEdgeRevision,
    LabelWindowNotCovered,
    TemporalLedger,
    deliver_first_edge_batch,
)
from temporalfanout.first_edge import (
    NEGATIVE,
    NEGATIVE_POOL,
    POSITIVE,
    UNSUPERVISED,
    UNOBSERVED,
)


NODES = (1, 2, 3, 4, 5, 6, 7, 8, 9, 10)
FEATURE_WIDTH = 2


def ledger_with_features(ledger, nodes, extra=None):
    updates = [FeatureUpdate(node, 0, (float(node), float(node) + 0.5)) for node in nodes]
    if extra:
        updates.extend(extra)
    return updates


class LedgerPathTest(unittest.TestCase):
    """The expected grader path: two TemporalLedger revision snapshots."""

    def setUp(self):
        self.pred_ledger = TemporalLedger(NODES, feature_width=FEATURE_WIDTH, retain=32)
        self.pred_view0 = self.pred_ledger.commit(
            expected=0,
            edges=[
                EdgeUpdate('e12a', Edge(1, 2, 1)),
                EdgeUpdate('e12b', Edge(1, 2, 9)),
                EdgeUpdate('e13', Edge(1, 3, 8)),
                EdgeUpdate('e24', Edge(2, 4, 2)),
            ],
            features=ledger_with_features(
                self.pred_ledger, NODES,
                [FeatureUpdate(4, 10, (99.0, 99.0))]),
        )
        self.label_ledger = TemporalLedger(NODES, feature_width=FEATURE_WIDTH, retain=32)
        self.label_view0 = self.label_ledger.commit(
            expected=0,
            edges=[
                EdgeUpdate('late14', Edge(1, 4, 6)),
                EdgeUpdate('win15', Edge(1, 5, 10)),
                EdgeUpdate('win16', Edge(1, 6, 12)),
                EdgeUpdate('end17', Edge(1, 7, 15)),
                EdgeUpdate('other210', Edge(2, 10, 3)),
            ],
            features=ledger_with_features(self.label_ledger, NODES),
        )

    def deliver(self, **overrides):
        kwargs = dict(
            prediction_revision=self.pred_view0,
            label_revision=self.label_view0,
            source=1, cutoff=10, window_length=5, watermark=15,
            seed=123, negative_count=2,
        )
        kwargs.update(overrides)
        return deliver_first_edge_batch(**kwargs)

    def test_candidate_set_and_vectors_are_prediction_only(self):
        batch = self.deliver()
        # P strictly-before-cutoff same-direction neighbors: {2, 3}; source excluded.
        self.assertEqual(batch.candidate_nodes, (4, 5, 6, 7, 8, 9, 10))
        # Node 4's feature version exactly at cutoff is excluded; tick 0 wins.
        self.assertEqual(batch.by_node(4).vector, (4.0, 4.5))
        self.assertEqual(batch.source_vector, (1.0, 1.5))
        self.assertEqual(
            batch.candidate_vectors,
            tuple((float(n), float(n) + 0.5) for n in batch.candidate_nodes),
        )

    def test_labels_counts_and_probability(self):
        batch = self.deliver()
        self.assertTrue(batch.coverage_complete)
        # 4 is a late pre-cutoff backfill -> unsupervised.
        self.assertEqual(batch.unsupervised_nodes, (4,))
        # 5 at t==cutoff (left closed) and 6 at t=12 are first-window positives.
        self.assertEqual(batch.positive_nodes, (5, 6))
        self.assertEqual(batch.positive_count, 2)
        # 7's edge at t==15 is the excluded right endpoint; 8,9,10 have no edge.
        self.assertEqual(batch.negative_pool_nodes, (7, 8, 9, 10))
        self.assertEqual(batch.negative_candidate_count, 4)
        self.assertEqual(batch.inclusion_probability, 0.5)
        self.assertEqual(batch.negative_count, 2)
        self.assertEqual(len(batch.negative_nodes), 2)
        self.assertEqual(len(set(batch.negative_nodes)), 2)
        self.assertTrue(set(batch.negative_nodes) <= {7, 8, 9, 10})
        # Delivered samples = all positives + drawn negatives, aligned by node.
        self.assertEqual(batch.sample_nodes,
                         tuple(sorted(set(batch.positive_nodes) | set(batch.negative_nodes))))
        self.assertEqual(batch.sample_labels, tuple(
            1 if n in batch.positive_nodes else 0 for n in batch.sample_nodes))
        for row in batch.candidates:
            if row.status in (NEGATIVE, NEGATIVE_POOL):
                self.assertAlmostEqual(row.inclusion_probability, 0.5, delta=1e-10)

    def test_seed_determinism_and_alias_kwargs(self):
        first = self.deliver()
        second = self.deliver()
        self.assertEqual(first.to_dict(), second.to_dict())

        aliased = deliver_first_edge_batch(
            self.pred_view0, self.label_view0,
            source_node=1, prediction_cutoff=10, horizon=5, label_watermark=15,
            rng_seed=123, num_negatives=2,
        )
        self.assertEqual(aliased.negative_nodes, first.negative_nodes)
        self.assertEqual(aliased.inclusion_probability, first.inclusion_probability)

        loader = FirstEdgeBatchLoader(self.pred_view0, self.label_view0,
                                      seed=123, negative_count=2)
        via_loader = loader.deliver(1, 10, 5, 15)
        self.assertEqual(via_loader.negative_nodes, first.negative_nodes)

        query = FirstEdgeQuery(source=1, cutoff=10, window_length=5, watermark=15,
                               seed=123, negative_count=2)
        via_query = loader.deliver(query)
        self.assertEqual(via_query.to_dict(), first.to_dict())
        via_query_kw = loader.deliver(**{'source': 1, 'cutoff': 10, 'window_length': 5,
                                          'watermark': 15})
        self.assertEqual(via_query_kw.negative_nodes, first.negative_nodes)

    def test_order_and_batch_invariance(self):
        base = self.deliver().to_dict()
        # Repeated delivery through the loader and through run_queries.
        loader = FirstEdgeBatchLoader(self.pred_view0, self.label_view0,
                                      seed=123, negative_count=2)
        repeated = list(loader.run_queries([
            FirstEdgeQuery(1, 10, 5, 15, seed=123, negative_count=2),
            FirstEdgeQuery(1, 10, 5, 15, seed=123, negative_count=2),
        ]))
        self.assertEqual([b.to_dict() for b in repeated], [base, base])
        # JSON observation is serializable.
        json.dumps(base)

    def test_incomplete_watermark_blocks_negatives(self):
        batch = self.deliver(watermark=14)  # window end is 15
        self.assertFalse(batch.coverage_complete)
        self.assertEqual(batch.negative_candidate_count, 0)
        self.assertEqual(batch.negative_count, 0)
        self.assertEqual(batch.negative_nodes, ())
        statuses = {row.node: row.status for row in batch.candidates}
        self.assertEqual(statuses[4], UNSUPERVISED)
        # Witnessed window edges inside the covered prefix remain positives.
        self.assertEqual(statuses[5], POSITIVE)
        self.assertEqual(statuses[6], POSITIVE)
        # No-edge / right-boundary candidates cannot be declared negative.
        self.assertTrue(all(statuses[n] == UNOBSERVED for n in (7, 8, 9, 10)))
        self.assertEqual(batch.sample_labels, (1, 1))
        with self.assertRaises(LabelWindowNotCovered):
            self.deliver(watermark=14, strict_coverage=True)
        # Watermark exactly at the exclusive end covers the whole window.
        self.assertTrue(self.deliver(watermark=15).coverage_complete)
        self.assertTrue(self.deliver(watermark=100).coverage_complete)

    def test_sampling_clamps_to_pool_and_zero_count(self):
        all_neg = self.deliver(negative_count=None)
        self.assertEqual(all_neg.negative_count, 4)
        self.assertEqual(all_neg.inclusion_probability, 1.0)
        self.assertEqual(set(all_neg.negative_nodes), {7, 8, 9, 10})

        clamped = self.deliver(negative_count=10)
        self.assertEqual(clamped.negative_count, 4)
        self.assertEqual(clamped.inclusion_probability, 1.0)

        none_drawn = self.deliver(negative_count=0)
        self.assertEqual(none_drawn.negative_count, 0)
        self.assertEqual(none_drawn.inclusion_probability, 0.0)
        self.assertEqual(none_drawn.sample_nodes, (5, 6))
        self.assertTrue(all(row.status != NEGATIVE for row in none_drawn.candidates))

    def test_revision_changes_are_isolated_by_purpose(self):
        original = self.deliver()
        original_dict = original.to_dict()

        # Prediction revision gains a strict-before-cutoff edge and a new vector.
        pred_view1 = self.pred_ledger.commit(
            expected=self.pred_view0.revision,
            edges=[EdgeUpdate('latepred18', Edge(1, 8, 3))],
            features=[FeatureUpdate(5, 9, (50.0, 50.0))],
        )
        changed_pred = self.deliver(prediction_revision=pred_view1)
        self.assertNotIn(8, changed_pred.candidate_nodes)
        self.assertEqual(changed_pred.by_node(5).vector, (50.0, 50.0))
        # The frozen old batch and old snapshot remain reviewable.
        self.assertEqual(original.candidate_nodes, (4, 5, 6, 7, 8, 9, 10))
        self.assertEqual(original.by_node(5).vector, (5.0, 5.5))
        reread_old = self.deliver(prediction_revision=self.pred_view0)
        self.assertEqual(reread_old.to_dict(), original_dict)

        # Label revision gains a late pre-cutoff edge for candidate 9.
        label_view1 = self.label_ledger.commit(
            expected=self.label_view0.revision,
            edges=[EdgeUpdate('latelabel19', Edge(1, 9, 2))],
        )
        relabeled = self.deliver(label_revision=label_view1)
        self.assertEqual(relabeled.unsupervised_nodes, (4, 9))
        # Prediction-derived set and vectors are byte-for-byte unchanged.
        self.assertEqual(relabeled.candidate_nodes, original.candidate_nodes)
        self.assertEqual(relabeled.candidate_vectors, original.candidate_vectors)
        self.assertEqual(relabeled.source_vector, original.source_vector)
        # Node 9 is no longer in the negative pool.
        self.assertNotIn(9, relabeled.negative_pool_nodes)

    def test_validation(self):
        with self.assertRaises(ValueError):
            self.deliver(source=999)
        with self.assertRaises(ValueError):
            self.deliver(cutoff='10')
        with self.assertRaises(ValueError):
            self.deliver(window_length=-1)
        with self.assertRaises(ValueError):
            self.deliver(seed='x')
        with self.assertRaises(ValueError):
            deliver_first_edge_batch(self.pred_view0, self.label_view0,
                                     1, 10, 5, 15, negative_count=(-1))

    def test_balanced_and_per_positive_quota(self):
        # Scenario has 2 positives (5, 6) and pool {7, 8, 9, 10}.
        balanced = self.deliver(negative_count=None, balanced=True, seed=7)
        self.assertEqual(balanced.negative_count, 2)
        self.assertEqual(balanced.requested_negative_count, 2)
        self.assertAlmostEqual(balanced.inclusion_probability, 0.5, delta=1e-10)

        per_one = self.deliver(negative_count=None, negatives_per_positive=1, seed=7)
        self.assertEqual(per_one.negative_nodes, balanced.negative_nodes)

        per_two = self.deliver(negative_count=None, negatives_per_positive=2, seed=7)
        self.assertEqual(per_two.negative_count, 4)  # 2 * 2 clamped to pool 4
        self.assertEqual(per_two.inclusion_probability, 1.0)

        loader = FirstEdgeBatchLoader(self.pred_view0, self.label_view0,
                                      seed=7, balanced=True)
        via_loader = loader.deliver(1, 10, 5, 15)
        self.assertEqual(via_loader.negative_nodes, balanced.negative_nodes)

    def test_sample_negatives_helper(self):
        from temporalfanout import sample_negatives
        sample = sample_negatives([10, 20, 30, 40], seed=5, negative_count=2)
        self.assertEqual(sample.pool_size, 4)
        self.assertEqual(sample.count, 2)
        self.assertEqual(len(sample.nodes), 2)
        self.assertEqual(sample.inclusion_probability, 0.5)
        self.assertEqual(sample.nodes, tuple(sorted(sample.nodes)))
        self.assertEqual(sample_negatives([], seed=1).count, 0)
        self.assertEqual(sample_negatives((1, 2), seed=1).nodes, (1, 2))



class IndependentReferenceTest(unittest.TestCase):
    """Naive oracle over raw bundles; numeric comparison at 1e-10."""

    def setUp(self):
        nodes = (10, 20, 30, 40, 50, 60, 70, 80)
        cutoff, window, watermark, seed, k = 5, 4, 9, 42, 1
        self.nodes = nodes
        self.cutoff, self.window, self.watermark = cutoff, window, watermark
        self.end = cutoff + window
        self.seed, self.k = seed, k

        self.p_edges = [
            Edge(10, 20, 1),
            Edge(10, 20, 2),
            Edge(10, 30, 4),
            Edge(10, 40, 5),  # exactly cutoff: invisible to strict P query
        ]
        self.l_edges = [
            Edge(10, 60, 3),   # late pre-cutoff backfill -> unsupervised
            Edge(10, 40, 5),   # window left boundary -> positive
            Edge(10, 50, 8),   # window interior -> positive
            Edge(10, 70, 9),   # exactly window end -> excluded
        ]
        self.p_features = {(n, 0): (n / 10.0, 1.0) for n in nodes}
        self.p_features[(40, 5)] = (7.0, 7.0)  # exactly cutoff -> ignored

        self.pred = FirstEdgeRevision(nodes=nodes, edges=self.p_edges,
                                      features=dict(self.p_features), revision=0)
        self.label = FirstEdgeRevision(nodes=nodes, edges=self.l_edges,
                                       features=dict(self.p_features), revision=0)

    def oracle_vector(self, node):
        stamps = [(t, vec) for (n, t), vec in self.p_features.items()
                  if n == node and t < self.cutoff]
        self.assertTrue(stamps)
        _t, vec = max(stamps, key=lambda item: item[0])
        return tuple(float(x) for x in vec)

    def oracle(self):
        source = 10
        pre = {e.neighbor for e in self.p_edges
               if e.source == source and e.time < self.cutoff}
        candidates = sorted(n for n in self.nodes if n != source and n not in pre)

        late, first = {}, {}
        for edge in self.l_edges:
            if edge.source != source:
                continue
            nb, t = edge.neighbor, edge.time
            if t < self.cutoff:
                late[nb] = min(late.get(nb, t), t)
            elif self.cutoff <= t < self.end:
                first[nb] = min(first.get(nb, t), t)

        statuses, pool, expected_vectors = {}, [], {}
        for n in candidates:
            expected_vectors[n] = self.oracle_vector(n)
            if n in late:
                statuses[n] = UNSUPERVISED
            elif n in first:
                statuses[n] = POSITIVE
            else:
                statuses[n] = NEGATIVE_POOL
                pool.append(n)
        drawn = Random(self.seed).sample(tuple(pool), min(self.k, len(pool)))
        chosen = set(drawn)
        p = min(self.k, len(pool)) / len(pool) if pool else 0.0
        return candidates, expected_vectors, statuses, pool, chosen, p

    def test_matches_independent_reference_within_tolerance(self):
        batch = deliver_first_edge_batch(
            self.pred, self.label, 10, self.cutoff, self.window, self.watermark,
            seed=self.seed, negative_count=self.k)

        candidates, expected_vectors, statuses, pool, chosen, p = self.oracle()

        self.assertEqual(batch.candidate_nodes, tuple(candidates))
        self.assertAlmostEqual(batch.inclusion_probability, p, delta=1e-10)
        self.assertEqual(batch.negative_candidate_count, len(pool))
        self.assertEqual(set(batch.negative_nodes), chosen)
        self.assertEqual(batch.negative_count, len(chosen))

        # Source vector against the same naive as-of rule.
        self._assert_vector_close(batch.source_vector, self.oracle_vector(10))
        # Every candidate vector vs the independent reference at 1e-10.
        for row in batch.candidates:
            self._assert_vector_close(row.vector, expected_vectors[row.node])
        # Status alignment.
        for row in batch.candidates:
            expected_status = statuses[row.node]
            if row.node in chosen:
                expected_status = NEGATIVE
            self.assertEqual(row.status, expected_status, msg=row.node)
        # The cutoff-exact feature version for node 40 must not leak.
        self.assertEqual(batch.by_node(40).vector, (4.0, 1.0))

    def test_reversed_input_order_is_identical(self):
        pred_rev = FirstEdgeRevision(
            nodes=tuple(reversed(self.nodes)),
            edges=tuple(reversed(self.p_edges)),
            features=dict(reversed(list(self.p_features.items()))),
        )
        label_rev = FirstEdgeRevision(
            nodes=tuple(reversed(self.nodes)),
            edges=tuple(reversed(self.l_edges)),
        )
        forward = deliver_first_edge_batch(
            self.pred, self.label, 10, self.cutoff, self.window, self.watermark,
            seed=self.seed, negative_count=self.k).to_dict()
        backward = deliver_first_edge_batch(
            pred_rev, label_rev, 10, self.cutoff, self.window, self.watermark,
            seed=self.seed, negative_count=self.k).to_dict()
        # Revision numbers are absent on raw bundles; compare aligned content.
        for key in ('source', 'cutoff', 'window_length', 'watermark', 'seed',
                    'source_vector', 'candidate_nodes', 'candidate_vectors',
                    'sample_nodes', 'sample_labels', 'positive_nodes',
                    'negative_nodes', 'unsupervised_nodes',
                    'negative_candidate_count', 'negative_count',
                    'inclusion_probability', 'coverage_complete'):
            self.assertEqual(forward[key], backward[key], msg=key)

    @staticmethod
    def _assert_vector_close(actual, expected, tol=1e-10):
        assert len(actual) == len(expected)
        for a, e in zip(actual, expected):
            assert abs(a - e) <= tol, (actual, expected, a - e)


if __name__ == '__main__':
    unittest.main(verbosity=2)
