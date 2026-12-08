def unique(ids):
    return tuple(dict.fromkeys(ids))


def next_frontier(block):
    return unique((*block.targets, *block.neighbors))
