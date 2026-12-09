"""Federated temporal fanout.

Historical edge events and feature records stay on the sites that own them.
Each site publishes its node set and the history window of every revision;
callers select one revision per site, then fan out a batch of root contexts.
Multi-hop neighborhoods that cross sites are followed by routing reads to the
neighbor's home site, while an offline site or a history-horizon gap only marks
the roots that need that site as temporarily unavailable.
"""

from .catalog import SiteCatalog, VersionCoverage
from .data_site import DataSite
from .errors import (FederationError, HistoryUnavailable, MissingFeature,
                     RootUnavailable, SiteOffline, UnknownRevision)
from .federation import Federation
from .features import FederatedFeatures
from .graph import FederatedGraph
from .loader import FederatedLoader
from .pinned import PinnedSite
from .results import FederatedBatch, RootResult

__all__ = ['DataSite', 'FederatedBatch', 'FederatedFeatures', 'FederatedGraph',
           'Federation', 'FederatedLoader', 'FederationError', 'HistoryUnavailable',
           'MissingFeature', 'PinnedSite', 'RootResult', 'RootUnavailable', 'SiteCatalog',
           'SiteOffline', 'UnknownRevision', 'VersionCoverage']
