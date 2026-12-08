"""Alternative import path for the first-directed-edge prediction batch API.

The canonical implementation lives in :mod:`temporalfanout.first_edge`; this
module re-exports its public surface so callers/tests can import the link
prediction entry points under the domain name.
"""

from .first_edge import (
    NEGATIVE,
    NEGATIVE_POOL,
    POSITIVE,
    UNSUPERVISED,
    UNOBSERVED,
    FirstEdgeBatch,
    FirstEdgeBatchLoader,
    FirstEdgeBuilder,
    FirstEdgeCandidate,
    FirstEdgeDataset,
    FirstEdgeError,
    FirstEdgeLoader,
    FirstEdgeQuery,
    FirstEdgeRevision,
    LabeledBatchLoader,
    LabelWindowNotCovered,
    LinkPredictionLoader,
    align_first_edge,
    build_first_edge_batch,
    build_labeled_first_edge_batch,
    deliver_first_edge_batch,
    deliver_labeled_batch,
    first_edge_batch,
)

__all__ = [
    'POSITIVE', 'NEGATIVE', 'NEGATIVE_POOL', 'UNSUPERVISED', 'UNOBSERVED',
    'FirstEdgeBatch', 'FirstEdgeBatchLoader', 'FirstEdgeBuilder',
    'FirstEdgeCandidate', 'FirstEdgeDataset', 'FirstEdgeError', 'FirstEdgeLoader',
    'FirstEdgeQuery', 'FirstEdgeRevision', 'LabeledBatchLoader',
    'LabelWindowNotCovered', 'LinkPredictionLoader',
    'align_first_edge', 'build_first_edge_batch', 'build_labeled_first_edge_batch',
    'deliver_first_edge_batch', 'deliver_labeled_batch', 'first_edge_batch',
]
