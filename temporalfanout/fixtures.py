from .edge import Edge
from .feature_table import FeatureTable
from .graph import TemporalGraph


def temporal_fixture():
    edges = (Edge(10, 30, 5), Edge(10, 20, 1), Edge(20, 40, 0), Edge(10, 20, 3),
             Edge(20, 30, 2), Edge(30, 40, 4), Edge(10, 40, 8))
    graph = TemporalGraph.build((10, 20, 30, 40, 50), edges)
    features = FeatureTable({10:(2., 0.), 20:(0., 2.), 30:(4., 2.), 40:(2., 4.), 50:(1., 3.)})
    return graph, features
