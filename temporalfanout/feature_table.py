from .vectors import feature_vector


class FeatureTable:
    def __init__(self, records):
        self._features = {key: feature_vector(vector) for key, vector in records.items()}
        widths = {len(vector) for vector in self._features.values()}
        if any(type(key) is not int for key in self._features) or len(widths) > 1:
            raise ValueError('feature table must have integer IDs and constant width')

    def get(self, node):
        try:
            return self._features[node]
        except KeyError as exc:
            raise ValueError(f'missing feature for node {node}') from exc
