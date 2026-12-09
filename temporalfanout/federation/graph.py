"""Federated read facade presenting the single-graph protocol to the sampler."""

from ..feature_history import FeatureHistory
from ..graph import TemporalGraph
from .handles import decode_handle, encode_handle


class FederatedGraph:
    """Routes graph reads to the pinned site that owns each node."""

    def __init__(self, pins, nodes):
        if not pins:
            raise ValueError('a federation needs at least one pinned site')
        self._pins = tuple(pins)
        self._home = {}
        for slot, pin in enumerate(self._pins):
            for node in pin.site.catalog.nodes:
                if node in self._home:
                    raise ValueError(f'node {node} is owned by more than one site')
                self._home[node] = slot
        directory = tuple(dict.fromkeys(nodes))
        if any(type(node) is not int for node in directory):
            raise ValueError('node directory must contain integers')
        missing = [node for node in directory if node not in self._home]
        if missing:
            raise ValueError(f'nodes without an owning site: {tuple(missing)}')
        self._directory = directory

    @classmethod
    def from_pins(cls, pins):
        directory = tuple(dict.fromkeys(node for pin in pins for node in pin.site.catalog.nodes))
        return cls(pins, directory)

    @property
    def pins(self):
        return self._pins

    def home_of(self, node):
        return self._pins[self._home[node]]

    def require(self, node):
        if type(node) is not int or node not in self._home:
            raise ValueError(f'unknown node: {node!r}')
        return self._home[node]

    def candidates(self, node, cutoff):
        slot = self.require(node)
        pin = self._pins[slot]
        local_offsets = pin.candidates(node, cutoff)
        return tuple(encode_handle(slot, offset) for offset in local_offsets)

    def endpoint(self, handle):
        slot, offset = decode_handle(handle)
        return self._pins[slot].endpoint(offset)

    def merged_view(self):
        """Baseline reference: materialize the same data into one graph."""
        edges, features = [], {}
        for pin in self._pins:
            site_edges, site_features = pin.export_for_merger()
            edges.extend(site_edges)
            overlap = features.keys() & site_features.keys()
            if overlap:
                raise ValueError(f'merged feature histories collide on {tuple(overlap)}')
            features.update(site_features)
        return TemporalGraph.build(self._directory, edges), FeatureHistory(features)
