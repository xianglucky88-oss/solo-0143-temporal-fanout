from .contexts import ContextTable
from .expansion import expand_row
from .frontier import next_frontier, unique
from .materialize import materialize_block
from .policy import MODE_UNIFORM, RecencyPolicy, UniformPolicy, make_policy
from .roots import map_roots
from .sampled import SampledGraph


class Sampler:
    """Hop-wise without-replacement temporal neighborhood sampler.

    ``mode='uniform'`` (default) keeps the historical equal-probability draw
    and equal-weight aggregation.  ``mode='recency'`` draws with
    time-monotone inclusion probabilities and the delivered blocks carry
    Horvitz-Thompson weights so ``embed`` remains an unbiased estimator of
    the strict causal full-neighborhood aggregation.
    """

    def __init__(self, graph, fanouts, seed=0, mode=MODE_UNIFORM, *,
                 recency_strength=2.0, recency=None):
        if type(seed) is not int:
            raise ValueError('seed must be an integer')
        self.graph, self.fanouts, self.seed = graph, fanouts, seed
        if recency is not None:
            if isinstance(recency, RecencyPolicy):
                policy = recency
            elif recency is True:
                policy = RecencyPolicy(recency_strength)
            elif recency is False:
                policy = UniformPolicy()
            else:
                raise ValueError('recency must be a boolean or a RecencyPolicy')
        else:
            policy = make_policy(mode, recency_strength)
        self.policy = policy
        self.mode = self.policy.mode

    def sample(self, roots):
        table = ContextTable()
        ids = map_roots(self.graph, table, roots)
        frontier, blocks, neighborhoods = unique(ids), [], []
        weighted = self.mode != MODE_UNIFORM
        for depth, count in enumerate(self.fanouts.sizes):
            rows = tuple(
                expand_row(self.graph, table, target, count, self.seed, depth, self.policy)
                for target in frontier
            )
            block, row_audits = materialize_block(depth, rows, weighted)
            blocks.append(block)
            neighborhoods.extend(row_audits)
            frontier = next_frontier(block)
        return SampledGraph(table.freeze(), ids, tuple(blocks), tuple(neighborhoods), self.mode)


class RecencySampler(Sampler):
    """Convenience constructor for the recency-priority unbiased mode."""

    def __init__(self, graph, fanouts, seed=0, *, strength=2.0):
        super().__init__(graph, fanouts, seed, mode='recency', recency_strength=strength)
