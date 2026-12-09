"""Failure types for federated history access.

Configuration errors (unknown sites, unknown or expired revisions, unknown
nodes) are raised eagerly. Per-root runtime failures — a site being offline or
a pinned revision not retaining the history a query needs — are represented by
:class:`RootUnavailable` so that a batch can still deliver its other roots.
"""


class FederationError(ValueError):
    """Base class for federation configuration and access problems."""


class SiteOffline(FederationError):
    """The site that owns the requested data cannot be reached."""

    def __init__(self, site, reason='site is offline'):
        self.site = site
        self.reason = reason
        super().__init__(f'site {site!r}: {reason}')


class HistoryUnavailable(FederationError):
    """The pinned revision cannot guarantee history up to the requested cutoff."""

    def __init__(self, site, cutoff, horizon, *, kind='history'):
        self.site = site
        self.cutoff = cutoff
        self.horizon = horizon
        self.kind = kind
        super().__init__(
            f'site {site!r}: pinned {kind} horizon {horizon} does not cover cutoff {cutoff}')


class UnknownRevision(FederationError):
    """A requested site revision was never published or has been pruned."""

    def __init__(self, site, revision):
        self.site = site
        self.revision = revision
        super().__init__(f'site {site!r}: unknown or expired revision {revision}')


class MissingFeature(FederationError):
    """The site holds the node but has no feature version before the cutoff."""

    def __init__(self, site, node, cutoff):
        self.site = site
        self.node = node
        self.cutoff = cutoff
        super().__init__(f'site {site!r}: missing feature for node {node} before {cutoff}')


class RootUnavailable(Exception):
    """One root cannot be answered; other roots in the batch remain valid."""

    def __init__(self, root, site, reason, *, kind='unavailable'):
        self.root = root
        self.site = site
        self.reason = reason
        self.kind = kind
        super().__init__(f'root {root!r} via site {site!r}: {reason}')
