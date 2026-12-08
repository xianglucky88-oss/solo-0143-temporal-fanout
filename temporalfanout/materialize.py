from .blocks import LayerBlock


def materialize_block(targets, adjacency):
    offsets, neighbors, events = [0], [], []
    for picks in adjacency:
        for local, event in picks:
            neighbors.append(local)
            events.append(event)
        offsets.append(len(neighbors))
    return LayerBlock(tuple(targets), tuple(offsets), tuple(neighbors), tuple(events))
