from .aggregation import embed
from .batch import Batch
from .partition import split
from .sample_stats import counts


class BatchLoader:
    def __init__(self, sampler, features, self_weight=0.5):
        if not 0 <= self_weight <= 1:
            raise ValueError('self weight must be between zero and one')
        self.sampler, self.features, self.self_weight = sampler, features, self_weight

    def run(self, roots, batch_size):
        for batch in split(roots, batch_size):
            sampled = self.sampler.sample(batch)
            vectors = embed(sampled, self.features, self.self_weight)
            yield Batch(batch, vectors, counts(sampled))
