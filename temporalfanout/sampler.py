from .contexts import ContextTable
from .expansion import expand
from .frontier import next_frontier, unique
from .materialize import materialize_block
from .roots import map_roots
from .sampled import SampledGraph


class Sampler:
    def __init__(self, graph, fanouts, seed=0):
        if type(seed) is not int:
            raise ValueError('seed must be an integer')
        self.graph, self.fanouts, self.seed = graph, fanouts, seed

    def sample(self, roots):
        table = ContextTable()
        ids = map_roots(self.graph, table, roots)
        frontier, blocks, event_ids = unique(ids), [], []
        for depth, count in enumerate(self.fanouts.sizes):
            adjacency = (expand(self.graph, table, target, count, self.seed, depth)
                         for target in frontier)
            block, names = materialize_block(frontier, adjacency)
            blocks.append(block)
            event_ids.append(names)
            frontier = next_frontier(block)
        return SampledGraph(table.freeze(), ids, tuple(blocks), tuple(event_ids))
