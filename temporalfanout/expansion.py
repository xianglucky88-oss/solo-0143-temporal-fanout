from .context import Context
from .draw import choose
from .seeding import random_for


def expand(graph, table, local, count, seed, depth):
    target = table[local]
    candidates = graph.candidates(target.node, target.cutoff)
    picks = choose(candidates, count, random_for(seed, depth, target))
    for position in picks:
        node, time = graph.endpoint(position)
        yield table.add(Context(node, time)), position, graph.event_id(position)
