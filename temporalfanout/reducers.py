from math import fsum


def mean_vectors(vectors):
    count = len(vectors)
    return tuple(fsum(value / count for value in column) for column in zip(*vectors, strict=True))


def weighted_mean_vectors(vectors, weights):
    """Sum weighted vector columns with accurate compensated summation.

    The caller supplies the Horvitz-Thompson coefficients
    ``1 / (N * pi_i)`` so the result is the unbiased neighborhood-mean
    estimator ``(1/N) * sum_i y_i / pi_i``.
    """
    return tuple(
        fsum(weight * value for weight, value in zip(weights, column, strict=True))
        for column in zip(*vectors, strict=True)
    )
