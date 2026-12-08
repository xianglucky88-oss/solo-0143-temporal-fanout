from .csr import CSR
from .edge import Edge


def build_csr(index, edges):
    rows = [[] for _ in index]
    for edge in edges:
        if not isinstance(edge, Edge) or edge.source not in index or edge.neighbor not in index:
            raise ValueError('edge references a missing node')
        rows[index[edge.source]].append((edge.time, edge.neighbor))
    offsets, times, neighbors = [0], [], []
    for row in rows:
        for time, neighbor in sorted(row):
            times.append(time)
            neighbors.append(neighbor)
        offsets.append(len(times))
    return CSR(tuple(offsets), tuple(times), tuple(neighbors))
