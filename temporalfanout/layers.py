from .blending import blend
from .reducers import mean_vectors, weighted_mean_vectors


def apply_layer(block, incoming, self_weight):
    next_vectors = {}
    for row, target in enumerate(block.targets):
        neighbors = block.row(row)
        own = incoming[target]
        if neighbors:
            if block.weighted:
                weights = block.row_weights(row)
                pooled = weighted_mean_vectors(
                    [incoming[neighbor] for neighbor in neighbors], weights
                )
            else:
                pooled = mean_vectors([incoming[neighbor] for neighbor in neighbors])
            next_vectors[target] = blend(own, pooled, self_weight)
        else:
            next_vectors[target] = own
    return next_vectors
