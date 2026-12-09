from dataclasses import dataclass

# Every logical payload element is metered the same way on both the direct and
# incremental paths, so the two paths are compared on an identical scale.
EDGE_RECORD_BYTES = 24       # source id, neighbor id and timestamp of one edge
FEATURE_TICK_BYTES = 8       # one effective-time entry of a feature history
FEATURE_SCALAR_BYTES = 8     # one float coordinate of a feature vector
INDEX_BYTES = 4              # one CSR offset / local-id lookup


@dataclass
class ReadMeter:
    bytes_read: int = 0
    adjacency_candidates: int = 0
    endpoint_lookups: int = 0
    feature_lookups: int = 0

    def charge(self, amount):
        self.bytes_read += amount


class MeteredGraph:
    """Adjacency reader that records every byte of the underlying CSR window."""

    def __init__(self, graph, meter):
        self._graph, self._meter = graph, meter

    def require(self, node):
        return self._graph.require(node)

    def candidates(self, node, cutoff):
        window = self._graph.candidates(node, cutoff)
        self._meter.adjacency_candidates += len(window)
        self._meter.charge(len(window) * EDGE_RECORD_BYTES)
        return window

    def endpoint(self, offset):
        self._meter.endpoint_lookups += 1
        self._meter.charge(EDGE_RECORD_BYTES + INDEX_BYTES)
        return self._graph.endpoint(offset)

    def event_id(self, offset):
        return self._graph.event_id(offset)


class MeteredFeatures:
    """Feature reader that records history ticks and the vectors actually read."""

    def __init__(self, history, meter):
        self._history, self._meter = history, meter

    def get_for(self, context):
        ticks = self._history.ticks_for(context.node)
        self._meter.charge(len(ticks) * FEATURE_TICK_BYTES)
        vector = self._history.get_for(context)
        self._meter.feature_lookups += 1
        self._meter.charge(len(vector) * FEATURE_SCALAR_BYTES + INDEX_BYTES)
        return vector
