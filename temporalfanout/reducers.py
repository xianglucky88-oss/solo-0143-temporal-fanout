from math import fsum


def mean_vectors(vectors):
    count = len(vectors)
    return tuple(fsum(value / count for value in column) for column in zip(*vectors, strict=True))
