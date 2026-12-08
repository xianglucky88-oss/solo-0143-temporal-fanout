def blend(own, pooled, self_weight):
    return tuple(self_weight * value + (1 - self_weight) * neighbor
                 for value, neighbor in zip(own, pooled, strict=True))
