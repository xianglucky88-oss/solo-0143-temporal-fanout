"""Feature lookup routed to each node's home site, pinned per revision."""


class FederatedFeatures:
    """Implements the ``get_for(context``) protocol expected by ``embed``."""

    def __init__(self, federated_graph):
        self._graph = federated_graph

    def get_for(self, context):
        pin = self._graph.home_of(context.node)
        return pin.feature_for(context)
