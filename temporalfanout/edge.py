from dataclasses import dataclass
from builtins import type as builtin_type


@dataclass(frozen=True, init=False)
class Edge:
    """A directed, timestamped edge carrying an optional event relation.

    ``relation`` labels the edge kind used by relation-aware confluence queries.
    Edges built without a relation are legacy untyped events: the plain neighbor
    query (``TemporalGraph.candidates``) keeps returning them exactly as before.
    The constructor also accepts the common alias keywords ``kind``/``rel``/
    ``type``/``edge_type``/``label`` so callers can name the relation however
    the local vocabulary prefers.
    """

    source: int
    neighbor: int
    time: int
    relation: object = None

    def __init__(self, source, neighbor, time, relation=None, *,
                 kind=None, rel=None, type=None, edge_type=None, label=None):
        if any(builtin_type(value) is not int for value in (source, neighbor, time)):
            raise ValueError('edge nodes and timestamps must be integers')
        for alias in (kind, rel, type, edge_type, label):
            if alias is not None:
                if relation is not None:
                    raise ValueError('edge relation was specified more than once')
                relation = alias
        object.__setattr__(self, 'source', source)
        object.__setattr__(self, 'neighbor', neighbor)
        object.__setattr__(self, 'time', time)
        object.__setattr__(self, 'relation', relation)
