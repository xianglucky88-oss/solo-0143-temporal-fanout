from .csr import CSR
from .edge import Edge


def build_csr(index, edges):
    rows = [[] for _ in index]
    for edge in edges:
        if not isinstance(edge, Edge) or edge.source not in index or edge.neighbor not in index:
            raise ValueError('edge references a missing node')
        rows[index[edge.source]].append((edge.time, edge.neighbor, edge.relation))
    offsets, times, neighbors, relations = [0], [], [], []
    for row in rows:
        # Sort by (time, neighbor) only: ties keep stable input order, exactly as
        # the untyped index did before relations existed.
        for time, neighbor, relation in sorted(row, key=lambda item: (item[0], item[1])):
            times.append(time)
            neighbors.append(neighbor)
            relations.append(relation)
        offsets.append(len(times))
    return CSR(tuple(offsets), tuple(times), tuple(neighbors), tuple(relations))
