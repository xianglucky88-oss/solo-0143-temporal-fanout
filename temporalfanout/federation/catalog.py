"""Public site catalogs: what nodes, revisions and history ranges a site serves."""

from dataclasses import dataclass, field


@dataclass(frozen=True)
class VersionCoverage:
    """Complete history retained by one published revision.

    ``start`` is the smallest tick that can ever be answered (inclusive) and
    ``horizon`` the strict upper bound of the guaranteed window: every edge
    time and feature effective tick strictly below ``horizon`` that the site
    has ever owned is present in this revision. A cutoff at or above the
    horizon cannot be answered without records the site may have pruned.
    """

    revision: int
    start: int
    horizon: int

    def __post_init__(self):
        for value in (self.revision, self.start, self.horizon):
            if type(value) is not int:
                raise ValueError('coverage bounds must be integers')
        if self.revision < 0 or self.horizon < self.start:
            raise ValueError('inconsistent version coverage window')

    def covers(self, cutoff):
        """Full-window membership: the site retains every tick in [start, cutoff)."""
        return self.start <= cutoff < self.horizon

    def within_horizon(self, cutoff):
        """Whether a cutoff can be answered without pruned history.

        Cutoffs below ``start`` are still answerable (the window before the
        first retained tick is simply empty); only a cutoff at or beyond the
        guaranteed horizon could need records the site no longer holds.
        """
        return cutoff < self.horizon


@dataclass(frozen=True)
class SiteCatalog:
    """Everything a site publishes about its data without exposing records."""

    site_id: str
    nodes: frozenset[int]
    coverage: dict[int, VersionCoverage] = field(default_factory=dict)

    def __post_init__(self):
        if not isinstance(self.site_id, str) or not self.site_id:
            raise ValueError('site id must be a nonempty string')
        nodes = frozenset(self.nodes)
        if any(type(node) is not int for node in nodes):
            raise ValueError('catalog nodes must be integers')
        object.__setattr__(self, 'nodes', nodes)
        object.__setattr__(self, 'coverage', dict(self.coverage))

    def revisions(self):
        return tuple(sorted(self.coverage))

    def coverage_for(self, revision):
        try:
            return self.coverage[revision]
        except KeyError:
            from .errors import UnknownRevision
            raise UnknownRevision(self.site_id, revision) from None
