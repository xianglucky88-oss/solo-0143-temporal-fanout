from math import isfinite


def feature_vector(raw):
    values = tuple(float(number) for number in raw)
    if not values or not all(map(isfinite, values)):
        raise ValueError('feature vectors must be nonempty and finite')
    return values
