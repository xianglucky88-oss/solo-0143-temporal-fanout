from dataclasses import dataclass
from hashlib import sha256
from typing import NamedTuple

from .context import Context


class ReadCursor(NamedTuple):
    revision: int
    request: str
    offset: int


@dataclass(frozen=True)
class ReadPage:
    batches: tuple
    next_cursor: ReadCursor | None


class BatchReplay:
    """Page over a fixed query and revision even after publication of newer data."""

    def __init__(self, view, roots, fanouts, *, seed=0, self_weight=0.5,
                 mode='uniform', recency_strength=2.0):
        self._roots = tuple(roots)
        if any(not isinstance(root, Context) for root in self._roots):
            raise ValueError('replay roots must be temporal contexts')
        for root in self._roots:
            view.graph.require(root.node)
        self._view = view
        self._loader = view.loader(
            fanouts, seed=seed, self_weight=self_weight,
            mode=mode, recency_strength=recency_strength,
        )
        # Identity is local to a particular in-memory revision view and query.
        key = (view.identity, tuple((root.node, root.cutoff) for root in self._roots),
               fanouts.sizes, seed, self_weight, mode, recency_strength)
        self._request = sha256(repr(key).encode()).hexdigest()

    def read(self, *, page_size, batch_size, cursor=None):
        if any(type(value) is not int or value < 1 for value in (page_size, batch_size)):
            raise ValueError('page size and batch size must be positive integers')
        offset = 0
        if cursor is not None:
            if not isinstance(cursor, ReadCursor) or (cursor.revision, cursor.request) != (self._view.revision, self._request):
                raise ValueError('cursor belongs to a different graph query or revision')
            offset = cursor.offset
            if type(offset) is not int or not 0 < offset < len(self._roots):
                raise ValueError('cursor offset is outside its query')
        end = offset + page_size
        batches = tuple(self._loader.run(self._roots[offset:end], batch_size))
        continuation = ReadCursor(self._view.revision, self._request, end) if end < len(self._roots) else None
        return ReadPage(batches, continuation)
