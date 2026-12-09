from bisect import bisect_left
from collections import defaultdict
from dataclasses import dataclass
from types import MappingProxyType

from .vectors import feature_vector


@dataclass(frozen=True)
class FeatureUpdate:
    node: int
    effective: int
    vector: tuple[float, ...] | None

    def __post_init__(self):
        if type(self.node) is not int or type(self.effective) is not int:
            raise ValueError('feature update requires integer node and effective time')
        if self.vector is not None:
            object.__setattr__(self, 'vector', feature_vector(self.vector))


class FeatureHistory:
    """Revision-local feature values selected strictly before a context cutoff."""

    def __init__(self, updates):
        groups = defaultdict(list)
        for (node, tick), vector in updates.items():
            groups[node].append((tick, vector))
        histories = {}
        for node, entries in groups.items():
            ordered = sorted(entries, key=lambda entry: entry[0])
            histories[node] = tuple(tick for tick, _ in ordered), tuple(value for _, value in ordered)
        self._histories = MappingProxyType(histories)

    def ticks_for(self, node):
        return self._histories.get(node, ((), ()))[0]

    def selection_for(self, context):
        """Return the effective tick selected strictly before the context cutoff."""
        ticks, values = self._histories.get(context.node, ((), ()))
        position = bisect_left(ticks, context.cutoff) - 1
        if position < 0 or values[position] is None:
            raise ValueError(f'missing feature for node {context.node} before {context.cutoff}')
        return ticks[position]

    def get_for(self, context):
        ticks, values = self._histories.get(context.node, ((), ()))
        position = bisect_left(ticks, context.cutoff) - 1
        if position < 0 or values[position] is None:
            raise ValueError(f'missing feature for node {context.node} before {context.cutoff}')
        return values[position]
