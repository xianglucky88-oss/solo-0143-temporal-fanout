"""Sampling policies for temporal neighborhoods.

``uniform`` reproduces the historical equal-probability without-replacement
draw exactly.  ``recency`` assigns every legal event a positive inclusion
probability that is strictly increasing with event time whenever a
budget-exceeding neighborhood contains events at different times, and
realizes those marginals with a deterministic randomized systematic grid
driven by the per-context seeded stream.

The systematic construction prescribes an arbitrary fixed-size design
vector ``pi`` with ``0 < pi_i <= 1`` and ``sum(pi) == k``: with one uniform
phase ``U`` and grid points ``U + j`` (``j = 0 .. k-1``) mapped through the
cumulative ``pi`` intervals, each event is selected with marginal ``pi_i``
and the sample always contains exactly ``k`` distinct candidate identities.
"""

from bisect import bisect_right
from dataclasses import dataclass
from math import isfinite


MODE_UNIFORM = 'uniform'
MODE_RECENCY = 'recency'
RECENCY_ALIASES = ('recency', 'recent')


@dataclass(frozen=True)
class PickedEvent:
    """One selected candidate identity and its design inclusion probability."""

    position: int
    probability: float


@dataclass(frozen=True)
class RowSelection:
    """Result of drawing one hop neighborhood.

    ``positions``/``probabilities`` describe every legal candidate in CSR
    order; ``picked`` lists the selected candidate positions in ascending
    CSR order together with their inclusion probabilities.
    """

    mode: str
    total: int
    budget: int
    positions: tuple[int, ...]
    probabilities: tuple[float, ...]
    picked: tuple[PickedEvent, ...]


def recency_coordinates(times):
    """Normalized event-time coordinate in ``[0, 1]`` within a window."""
    if not times:
        return ()
    earliest, latest = min(times), max(times)
    if latest == earliest:
        return tuple(0.0 for _ in times)
    span = latest - earliest
    return tuple((time - earliest) / span for time in times)


def recency_inclusion_probabilities(times, budget, strength=2.0):
    """Prescribed fixed-size inclusion probabilities, monotone in time.

    Raw recency scores are ``1 + strength * r_i``.  A water-filling solve
    ``pi_i = min(1, c * score_i)`` with ``sum(pi) = budget`` keeps every
    probability a valid ``(0, 1]`` value while preserving strict recency
    ordering between distinct time groups.
    """
    n = len(times)
    if budget >= n:
        return tuple(1.0 for _ in range(n))
    if budget <= 0:
        return tuple(0.0 for _ in range(n))
    coordinates = recency_coordinates(times)
    scores = tuple(1.0 + strength * coordinate for coordinate in coordinates)

    def total_at(c):
        return sum(min(1.0, c * score) for score in scores)

    low, high = 0.0, 1.0
    while total_at(high) < budget:
        high *= 2.0
    for _ in range(72):
        middle = (low + high) * 0.5
        if total_at(middle) < budget:
            low = middle
        else:
            high = middle
    scale = (low + high) * 0.5
    return tuple(min(1.0, scale * score) for score in scores)


def systematic_indices(probabilities, budget, phase):
    """Map the systematic grid to candidate indices.

    Returns candidate indices in ascending grid order (the mapping is
    non-decreasing); callers that need ascending CSR order sort again.
    """
    bounds = [0.0]
    for probability in probabilities:
        bounds.append(bounds[-1] + probability)
    indices = []
    last = len(probabilities) - 1
    for step in range(budget):
        point = phase + step
        index = bisect_right(bounds, point) - 1
        if index < 0:
            index = 0
        elif index > last:
            index = last
        indices.append(index)
    return tuple(indices)


def systematic_subset_distribution(probabilities, budget):
    """Exact ``(subset_indices, mass)`` distribution over the phase ``U``.

    The selected subset only changes at phase breakpoints where a grid
    point crosses a cumulative probability boundary; each open phase
    interval has length equal to its probability mass.  Floating-point
    rounding can create phase slivers of width around machine epsilon at
    capped boundaries; those never form a valid ``budget``-sized sample and
    are folded out (their mass is below ``1e-15``).
    """
    n = len(probabilities)
    bounds = [0.0]
    for probability in probabilities:
        bounds.append(bounds[-1] + probability)
    breaks = {0.0, 1.0}
    for boundary in bounds[1:-1]:
        for step in range(budget):
            phase = boundary - step
            if 0.0 < phase < 1.0:
                breaks.add(phase)
    points = sorted(breaks)
    distribution = {}
    for left, right in zip(points, points[1:]):
        phase = (left + right) * 0.5
        subset = tuple(sorted(set(systematic_indices(probabilities, budget, phase))))
        if len(subset) != budget:
            continue
        distribution[subset] = distribution.get(subset, 0.0) + (right - left)
    total = sum(distribution.values())
    if total > 0.0:
        distribution = {subset: mass / total for subset, mass in distribution.items()}
    return tuple(sorted(distribution.items(), key=lambda item: item[0]))


@dataclass(frozen=True)
class UniformPolicy:
    """Historical equal-probability without-replacement sampling."""

    mode: str = MODE_UNIFORM

    def select(self, candidates, time_of, budget, generator):
        from .draw import choose

        positions = tuple(candidates)
        n = len(positions)
        # Pass the original candidate range to the historical draw so the
        # seeded random stream is consumed exactly as in uniform mode.
        picked_positions = choose(candidates, budget, generator)
        if budget >= n:
            probabilities = tuple(1.0 for _ in positions)
        elif budget <= 0:
            probabilities = tuple(0.0 for _ in positions)
        else:
            uniform = budget / n
            probabilities = tuple(uniform for _ in positions)
        index_of = {position: index for index, position in enumerate(positions)}
        picked = tuple(PickedEvent(position, probabilities[index_of[position]])
                       for position in picked_positions)
        return RowSelection(self.mode, n, budget, positions, probabilities, picked)


@dataclass(frozen=True)
class RecencyPolicy:
    """Recency-priority design with verifiable inclusion probabilities."""

    strength: float = 2.0
    mode: str = MODE_RECENCY

    def __post_init__(self):
        strength = self.strength
        if isinstance(strength, bool) or not isinstance(strength, (int, float)):
            raise ValueError('recency strength must be a finite nonnegative number')
        strength = float(strength)
        if not isfinite(strength) or strength < 0.0:
            raise ValueError('recency strength must be a finite nonnegative number')
        object.__setattr__(self, 'strength', strength)

    def inclusion_probabilities(self, times, budget):
        return recency_inclusion_probabilities(times, budget, self.strength)

    def select(self, candidates, time_of, budget, generator):
        positions = tuple(candidates)
        times = tuple(time_of(position) for position in positions)
        n = len(positions)
        probabilities = self.inclusion_probabilities(times, budget)
        if budget >= n:
            picked = tuple(PickedEvent(position, probabilities[index])
                           for index, position in enumerate(positions))
            return RowSelection(self.mode, n, budget, positions, probabilities, picked)
        if budget <= 0:
            return RowSelection(self.mode, n, budget, positions, probabilities, ())
        phase = generator.random()
        chosen = systematic_indices(probabilities, budget, phase)
        chosen = tuple(sorted(chosen))
        if len(set(chosen)) != budget:
            # Rounding edge at a cumulative boundary (measure ~eps): fall
            # back to the seeded WOR draw so the without-replacement
            # invariant holds for every realized phase.
            fallback = tuple(sorted(generator.sample(positions, budget)))
            index_of = {position: index for index, position in enumerate(positions)}
            chosen = tuple(index_of[position] for position in fallback)
        picked = tuple(PickedEvent(positions[index], probabilities[index]) for index in chosen)
        return RowSelection(self.mode, n, budget, positions, probabilities, picked)


def make_policy(mode, recency_strength=2.0):
    if isinstance(mode, (UniformPolicy, RecencyPolicy)):
        return mode
    if mode == MODE_UNIFORM:
        return UniformPolicy()
    if mode in RECENCY_ALIASES:
        return RecencyPolicy(recency_strength)
    raise ValueError(f'unknown sampling mode: {mode!r}')
