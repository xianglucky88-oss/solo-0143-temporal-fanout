"""Federation assembly: choose one published revision per site."""

from .data_site import DataSite
from .features import FederatedFeatures
from .graph import FederatedGraph


class Federation:
    """A set of sites with one selected revision for each of them."""

    def __init__(self, sites, selection=None):
        sites = tuple(sites)
        if not sites or any(not isinstance(site, DataSite) for site in sites):
            raise ValueError('a federation needs DataSite members')
        ids = [site.site_id for site in sites]
        if len(set(ids)) != len(ids):
            raise ValueError('site ids must be unique within a federation')
        if selection is None:
            selection = {}
        if any(site_id not in ids for site_id in selection):
            raise ValueError('version selection names an unknown site')
        self._sites = tuple(sites)
        self._by_id = {site.site_id: site for site in sites}
        # Pinning eagerly rejects unknown or pruned revisions before any query.
        self._pins = tuple(site.pin(selection.get(site.site_id)) for site in sites)
        self._graph = FederatedGraph.from_pins(self._pins)
        self._features = FederatedFeatures(self._graph)

    @property
    def sites(self):
        return self._sites

    @property
    def pins(self):
        return self._pins

    @property
    def graph(self):
        return self._graph

    @property
    def features(self):
        return self._features

    def catalogs(self):
        return tuple(site.catalog for site in self._sites)

    def set_online(self, site_id, flag):
        self._by_id[site_id].set_online(flag)

    def loader(self, fanouts, *, seed=0, self_weight=0.5):
        from .loader import FederatedLoader
        return FederatedLoader(self._graph, self._features, fanouts, seed=seed, self_weight=self_weight)

    def merged_baseline(self):
        """Reference graph/feature view of the same pinned revisions."""
        return self._graph.merged_view()
