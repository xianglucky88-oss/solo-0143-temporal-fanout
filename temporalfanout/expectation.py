"""Exact expected-output checks for the recency design.

The recency estimator is Horvitz-Thompson unbiased for the strict causal
full-neighborhood aggregation at every hop.  For bounded graphs the exact
expectation can be evaluated by enumerating the systematic design's phase
interval distribution for every neighborhood, multiplying independent
row masses along the forward hop tree, and running the production
:func:`~temporalfanout.aggregation.embed` on each joint scenario.  The
mass-weighted result is the mathematical expectation of the delivered
recency aggregation (including the library's per-depth frontier
re-expansion and self-mixing).
"""

from itertools import product
from math import fsum

from .blocks import LayerBlock
from .context import Context
from .frontier import unique
from .policy import RecencyPolicy, systematic_subset_distribution
from .sampled import SampledGraph


class _Registry:
    def __init__(self, contexts=(), ids=None):
        self.items = list(contexts)
        self.ids = dict(ids or {context: index for index, context in enumerate(self.items)})

    def add(self, context):
        if context not in self.ids:
            self.ids[context] = len(self.items)
            self.items.append(context)
        return self.ids[context]

    def clone(self):
        return _Registry(tuple(self.items), dict(self.ids))


def _row_outcomes(graph, context, budget, policy):
    candidates = tuple(graph.candidates(context.node, context.cutoff))
    total = len(candidates)
    times = tuple(graph.endpoint(position)[1] for position in candidates)
    probabilities = policy.inclusion_probabilities(times, budget)
    if budget >= total:
        subsets = ((tuple(range(total)), 1.0),)
    elif budget <= 0:
        subsets = (((), 1.0),)
    else:
        subsets = systematic_subset_distribution(probabilities, budget)
    outcomes = []
    for indices, mass in subsets:
        if mass <= 0.0:
            continue
        edges = []
        for index in indices:
            position = candidates[index]
            neighbor, time = graph.endpoint(position)
            probability = probabilities[index]
            weight = 1.0 / (total * probability) if probability > 0.0 and total else 0.0
            edges.append((position, neighbor, time, probability, weight))
        outcomes.append((edges, mass))
    return outcomes


def enumerated_expected_embed(graph, roots, fanouts, features, self_weight=0.5, policy=None):
    """Return the exact expected root vectors of recency sampling.

    Only practical for small graphs because the joint scenario tree is
    enumerated exhaustively.  Compare against a full-budget
    ``Sampler(...).sample(roots)`` plus :func:`embed` to verify the
    unbiasedness contract.
    """
    from .aggregation import embed

    policy = policy or RecencyPolicy()
    sizes = tuple(fanouts.sizes)
    registry = _Registry()
    root_ids = tuple(registry.add(root) for root in roots)
    initial_frontier = unique(root_ids)

    # Each state is (registry, frontier, blocks, mass).
    states = [(_Registry(tuple(registry.items), dict(registry.ids)), initial_frontier, (), 1.0)]
    for depth, budget in enumerate(sizes):
        next_states = []
        for reg, frontier, blocks, mass in states:
            row_options = []
            for local in frontier:
                context = reg.items[local]
                row_options.append(_row_outcomes(graph, context, budget, policy))
            for combo in product(*row_options):
                branch_reg = reg.clone()
                offsets = [0]
                neighbors, positions, probabilities, weights = [], [], [], []
                for target_local, (edges, _row_mass) in zip(frontier, combo, strict=True):
                    for position, _neighbor, _time, probability, weight in edges:
                        neighbor_node, event_time = graph.endpoint(position)
                        child = branch_reg.add(Context(neighbor_node, event_time))
                        neighbors.append(child)
                        positions.append(position)
                        probabilities.append(probability)
                        weights.append(weight)
                    offsets.append(len(neighbors))
                row_mass = 1.0
                for _edges, row_mass_value in combo:
                    row_mass *= row_mass_value
                block = LayerBlock(
                    targets=tuple(frontier),
                    offsets=tuple(offsets),
                    neighbors=tuple(neighbors),
                    edge_positions=tuple(positions),
                    weighted=True,
                    probabilities=tuple(probabilities),
                    weights=tuple(weights),
                )
                new_frontier = unique((*block.targets, *block.neighbors))
                next_states.append((branch_reg, new_frontier, (*blocks, block), mass * row_mass))
        states = next_states

    terms = None
    total_mass = 0.0
    for reg, _frontier, blocks, mass in states:
        sample = SampledGraph(tuple(reg.items), root_ids, blocks, (), 'recency')
        vectors = embed(sample, features, self_weight)
        if terms is None:
            terms = [[[] for _component in vector] for vector in vectors]
        for root_index, vector in enumerate(vectors):
            for component, value in enumerate(vector):
                terms[root_index][component].append(mass * value)
        total_mass += mass
    expected = tuple(
        tuple(fsum(component_terms) for component_terms in root_terms)
        for root_terms in terms
    )
    return expected, total_mass


# Short public alias for the exact expectation entry point.
expected_embed = enumerated_expected_embed
