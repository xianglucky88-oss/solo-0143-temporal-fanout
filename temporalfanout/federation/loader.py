"""Root-by-root fanout over pinned sites with per-root failure isolation."""

from ..aggregation import embed
from ..context import Context
from ..partition import split
from ..sampler import Sampler
from ..sample_stats import counts
from .errors import FederationError, HistoryUnavailable, MissingFeature, SiteOffline
from .results import FederatedBatch, RootResult

_ROOT_FAILURES = (SiteOffline, HistoryUnavailable, MissingFeature)


class FederatedLoader:
    """Run temporal fanouts without moving raw history to a single view.

    Each root is sampled and embedded on its own: the random substream for a
    root depends only on the seed, hop, node and cutoff, so an isolated root
    draws exactly the same edges (in the same order) as it would inside a
    merged batch. A site outage or a history-horizon gap therefore fails one
    root instead of rejecting the whole batch.
    """

    def __init__(self, graph, features, fanouts, *, seed=0, self_weight=0.5):
        if not 0 <= self_weight <= 1:
            raise ValueError('self weight must be between zero and one')
        self._sampler = Sampler(graph, fanouts, seed)
        self._graph = graph
        self.features = features
        self.self_weight = self_weight

    def run(self, roots, batch_size):
        roots = tuple(roots)
        if any(not isinstance(root, Context) for root in roots):
            raise ValueError('roots must be temporal contexts')
        for batch_roots in split(roots, batch_size):
            yield FederatedBatch(batch_roots, tuple(self._run_root(root) for root in batch_roots))

    def run_all(self, roots, batch_size=64):
        """Flatten batches while preserving the full root input order."""
        return tuple(result for batch in self.run(roots, batch_size) for result in batch.results)

    def _run_root(self, root):
        pin = self._graph.home_of(root.node)
        try:
            sampled = self._sampler.sample((root,))
            vector = embed(sampled, self.features, self.self_weight)[0]
        except _ROOT_FAILURES as exc:
            return RootResult(root, False, site=exc.site, reason=str(exc), kind=exc.__class__.__name__)
        except FederationError as exc:
            # Any other site-access problem still belongs to this root only.
            return RootResult(root, False, site=pin.site_id, reason=str(exc), kind=exc.__class__.__name__)
        return RootResult(root, True, vector=vector, counts=counts(sampled), site=pin.site_id)
