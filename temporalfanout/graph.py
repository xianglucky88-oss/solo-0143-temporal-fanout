from bisect import bisect_left

from .graph_build import build_csr
from .node_ids import positions
from .windows import before


class TemporalGraph:
    def __init__(self, index, csr):
        self._index, self._csr = index, csr
        self._relation_index = self._build_relation_index(csr)

    @classmethod
    def build(cls, nodes, edges):
        index = positions(nodes)
        return cls(index, build_csr(index, edges))

    @staticmethod
    def _build_relation_index(csr):
        """Map ``(source_row, relation)`` to CSR-ordered edge records.

        Each record is ``(time, neighbor_node, csr_offset)`` and stays sorted by
        ``(time, neighbor)`` because the CSR row was built that way.  Untyped
        legacy edges carry ``relation is None`` and are indexed under ``None``.
        """
        index = {}
        relations = csr.relations or ()
        for row in range(len(csr.offsets) - 1):
            start, end = csr.row(row)
            groups = {}
            for offset in range(start, end):
                relation = relations[offset] if offset < len(relations) else None
                groups.setdefault(relation, []).append(
                    (csr.times[offset], csr.neighbors[offset], offset))
            for relation, records in groups.items():
                index[(row, relation)] = tuple(records)
        return index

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

    def relation_records(self, node, relation):
        """All outgoing ``(time, neighbor, offset)`` records for one relation."""
        row = self.require(node)
        return self._relation_index.get((row, relation), ())

    def relation_before(self, node, relation, cutoff):
        """Records for ``node``/``relation`` with ``time < cutoff``.

        The returned tuple is a prefix of the CSR-ordered record sequence, so it
        is sorted by ``(time, neighbor, offset)``.  The cutoff comparison is
        strict, mirroring :meth:`candidates`.
        """
        if type(cutoff) is not int:
            raise ValueError('cutoff must be an integer timestamp')
        records = self.relation_records(node, relation)
        end = bisect_left(records, (cutoff,))
        return records[:end]

    def relations_of(self, node):
        row = self.require(node)
        return tuple(relation for (source_row, relation) in self._relation_index
                     if source_row == row)
