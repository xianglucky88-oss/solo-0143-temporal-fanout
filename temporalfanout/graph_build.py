from .csr import CSR
from .edge import Edge


def _coerce(edges):
    for entry in edges:
        if isinstance(entry, tuple) and len(entry) == 2 and isinstance(entry[1], Edge):
            yield entry
        elif isinstance(entry, Edge):
            yield None, entry
        else:
            yield entry


def build_csr(index, edges):
    rows = [[] for _ in index]
    for event_id, edge in _coerce(edges):
        if not isinstance(edge, Edge) or edge.source not in index or edge.neighbor not in index:
            raise ValueError('edge references a missing node')
        rows[index[edge.source]].append((edge.time, edge.neighbor, event_id))
    offsets, times, neighbors, event_ids = [0], [], [], []
    for row in rows:
        for time, neighbor, event_id in sorted(row):
            times.append(time)
            neighbors.append(neighbor)
            event_ids.append(event_id)
        offsets.append(len(times))
    return CSR(tuple(offsets), tuple(times), tuple(neighbors), tuple(event_ids))
