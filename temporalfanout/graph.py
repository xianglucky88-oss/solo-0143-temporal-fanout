from .graph_build import build_csr
from .node_ids import positions
from .windows import before


class TemporalGraph:
    def __init__(self, index, csr):
        self._index, self._csr = index, csr

    @classmethod
    def build(cls, nodes, edges):
        index = positions(nodes)
        return cls(index, build_csr(index, edges))

    def require(self, node):
        if type(node) is not int or node not in self._index:
            raise ValueError(f'unknown node: {node!r}')
        return self._index[node]

    def candidates(self, node, cutoff):
        if type(cutoff) is not int:
            raise ValueError('cutoff must be an integer timestamp')
        return before(self._csr, self.require(node), cutoff)

    def endpoint(self, offset):
        return self._csr.neighbors[offset], self._csr.times[offset]

    def event_id(self, offset):
        return self._csr.event_ids[offset]
