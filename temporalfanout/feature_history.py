from bisect import bisect_left, bisect_right
from collections import defaultdict
from dataclasses import dataclass
from fractions import Fraction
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

    def __init__(self, updates, width=None):
        groups = defaultdict(list)
        for (node, tick), vector in updates.items():
            groups[node].append((tick, vector))
        histories = {}
        inferred_width = width
        for node, entries in groups.items():
            ordered = sorted(entries, key=lambda entry: entry[0])
            ticks = tuple(tick for tick, _ in ordered)
            values = tuple(value for _, value in ordered)
            histories[node] = (ticks, values)
            if inferred_width is None:
                for value in values:
                    if value is not None:
                        inferred_width = len(value)
                        break
        self._histories = MappingProxyType(histories)
        self._width = inferred_width if isinstance(inferred_width, int) and inferred_width > 0 else 0

    @property
    def width(self):
        """Constant feature dimension known to this revision (0 if unknowable)."""
        return self._width

    def nodes(self):
        return tuple(self._histories)

    def get_for(self, context):
        ticks, values = self._histories.get(context.node, ((), ()))
        position = bisect_left(ticks, context.cutoff) - 1
        if position < 0 or values[position] is None:
            raise ValueError(f'missing feature for node {context.node} before {context.cutoff}')
        return values[position]

    def baseline_before(self, node, start):
        """Feature version in effect strictly before ``start`` (``start`` excluded)."""
        ticks, values = self._histories.get(node, ((), ()))
        position = bisect_left(ticks, start) - 1
        if position < 0 or values[position] is None:
            raise ValueError(f'missing baseline feature for node {node} before {start}')
        return values[position]

    def weighted_window(self, node, start, end):
        """Duration-weighted mean feature over the half-open interval ``[start, end)``.

        Every feature version covers ``[effective, next_effective)`` and each
        segment contributes ``duration * vector``.  Weights are accumulated as
        exact rationals so scaling every timestamp by a common factor (e.g.
        1_000_000) yields bit-identical float vectors.

        Returns ``(baseline, average)`` where ``baseline`` is the version active
        strictly before ``start``.  Raises ``ValueError`` when the baseline is
        absent or when any positive-length sub-interval of the window is not
        covered by a live (non-tombstone) feature version.
        """
        if type(start) is not int or type(end) is not int or end < start:
            raise ValueError('feature window requires integer bounds with start <= end')
        baseline = self.baseline_before(node, start)
        width = len(baseline)
        total_duration = end - start
        if total_duration == 0:
            return baseline, baseline

        ticks, values = self._histories.get(node, ((), ()))
        numerators = [Fraction(0) for _ in range(width)]
        covered = 0
        # Version active at the left-closed start: latest tick <= start.
        index = bisect_right(ticks, start) - 1
        current = start
        while current < end:
            if index < 0 or index >= len(ticks):
                raise ValueError(
                    f'positive-duration feature gap for node {node} over [{start},{end})')
            next_tick = ticks[index + 1] if index + 1 < len(ticks) else end
            segment_end = min(end, next_tick)
            duration = segment_end - current
            if duration > 0:
                value = values[index]
                if value is None:
                    raise ValueError(
                        f'positive-duration feature gap for node {node} over '
                        f'[{current},{segment_end})')
                if len(value) != width:
                    raise ValueError(f'feature width mismatch for node {node}')
                for component, item in enumerate(value):
                    numerators[component] += Fraction(duration) * Fraction(item)
                covered += duration
            current = segment_end
            if current >= end:
                break
            index += 1

        if covered != total_duration:
            raise ValueError(
                f'positive-duration feature gap for node {node} over [{start},{end})')
        average = tuple(float(numerator / total_duration) for numerator in numerators)
        return baseline, average
