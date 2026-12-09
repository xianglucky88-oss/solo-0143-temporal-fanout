from .blocks import LayerBlock


def materialize_block(targets, adjacency):
    offsets, neighbors, events, event_names = [0], [], [], []
    for picks in adjacency:
        for local, event, name in picks:
            neighbors.append(local)
            events.append(event)
            event_names.append(name)
        offsets.append(len(neighbors))
    return (LayerBlock(tuple(targets), tuple(offsets), tuple(neighbors), tuple(events)),
            tuple(event_names))
