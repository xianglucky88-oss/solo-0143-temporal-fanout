"""Alternative import path for labeled training-batch delivery.

Canonical implementation: :mod:`temporalfanout.first_edge`.
"""

from .first_edge import (
    FirstEdgeBatch,
    FirstEdgeBatchLoader,
    FirstEdgeCandidate,
    FirstEdgeQuery,
    FirstEdgeRevision,
    LabeledBatchLoader,
    align_first_edge,
    build_first_edge_batch,
    deliver_first_edge_batch,
)

__all__ = [
    'FirstEdgeBatch', 'FirstEdgeBatchLoader', 'FirstEdgeCandidate',
    'FirstEdgeQuery', 'FirstEdgeRevision', 'LabeledBatchLoader',
    'align_first_edge', 'build_first_edge_batch', 'deliver_first_edge_batch',
]
