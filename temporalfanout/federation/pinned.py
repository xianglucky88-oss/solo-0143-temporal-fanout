"""An immutable, version-pinned view onto one site."""

from dataclasses import dataclass

from .errors import HistoryUnavailable


@dataclass(frozen=True)
class PinnedSite:
    """Site access bound to one published revision.

    The view survives later commits and retention pruning at the owning site;
    its snapshot data is already captured. It enforces the revision's published
    history horizon so callers never mistake missing data for an empty window.
    """

    site: object
    snapshot: object

    @property
    def site_id(self):
        return self.site.site_id

    @property
    def revision(self):
        return self.snapshot.revision

    @property
    def coverage(self):
        return self.snapshot.coverage

    @property
    def catalog(self):
        return self.site.catalog

    def candidates(self, node, cutoff):
        self._guard(node, cutoff, 'edge')
        return self.snapshot.graph.candidates(node, cutoff)

    def endpoint(self, offset):
        # Endpoint reads only happen for handles already returned by the same
        # snapshot; the online gate still applies to remote access.
        self.site.require_online()
        return self.snapshot.graph.endpoint(offset)

    def feature_for(self, context):
        self._guard(context.node, context.cutoff, 'feature')
        try:
            return self.snapshot.features.get_for(context)
        except ValueError as exc:
            from .errors import MissingFeature
            raise MissingFeature(self.site_id, context.node, context.cutoff) from exc

    def export_for_merger(self):
        """Administrative baseline only: full records for an in-process merge.

        Production federation never calls this; it exists so tests can build
        the equivalent complete view and prove numeric agreement.
        """
        return tuple(self.snapshot.edges.values()), dict(self.snapshot.feature_updates)

    def _guard(self, node, cutoff, kind):
        self.site.require_online()
        coverage = self.snapshot.coverage
        if not coverage.within_horizon(cutoff):
            raise HistoryUnavailable(self.site_id, cutoff, coverage.horizon, kind=kind)
        if node not in self.site._owned:
            raise ValueError(f'node {node!r} is not owned by site {self.site_id!r}')
