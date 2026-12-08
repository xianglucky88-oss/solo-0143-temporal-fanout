from .context import Context
from .edge import Edge
from .feature_table import FeatureTable
from .graph import TemporalGraph


def temporal_fixture():
    edges = (Edge(10, 30, 5), Edge(10, 20, 1), Edge(20, 40, 0), Edge(10, 20, 3),
             Edge(20, 30, 2), Edge(30, 40, 4), Edge(10, 40, 8))
    graph = TemporalGraph.build((10, 20, 30, 40, 50), edges)
    features = FeatureTable({10:(2., 0.), 20:(0., 2.), 30:(4., 2.), 40:(2., 4.), 50:(1., 3.)})
    return graph, features


def recency_fixture():
    """Small strict-causal two-hop graph with time spread and parallel edges.

    Root ``Context(1, 100)`` has five legal events at times
    ``[10, 10, 20, 30, 40]``; the two ``Edge(1, 2, 10)`` entries are
    parallel edges sharing neighbor and time but keep distinct CSR
    identities.  Hop-two windows tighten to the sampled event time.
    """
    edges = (
        Edge(1, 2, 10), Edge(1, 2, 10), Edge(1, 3, 20), Edge(1, 4, 30), Edge(1, 5, 40),
        Edge(2, 6, 2), Edge(2, 6, 2), Edge(2, 7, 8),
        Edge(3, 6, 5), Edge(3, 8, 15),
        Edge(4, 8, 10),
        Edge(5, 9, 35),
    )
    graph = TemporalGraph.build((1, 2, 3, 4, 5, 6, 7, 8, 9), edges)
    features = FeatureTable({
        1: (2., 0.), 2: (0., 2.), 3: (1., 1.), 4: (2., 2.), 5: (4., 0.),
        6: (0., 4.), 7: (4., 4.), 8: (2., 6.), 9: (6., 2.),
    })
    roots = (Context(1, 100), Context(1, 50))
    return graph, features, roots
