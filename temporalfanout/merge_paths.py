"""Alias module for the confluence (merge-path) feature.

The implementation lives in :mod:`temporalfanout.confluence`; this module
re-exports its public surface for callers that prefer the "merge paths" name.
"""

from .confluence import *  # noqa: F401,F403
from .confluence import (  # noqa: F401
    ConfluenceBatch,
    ConfluenceBatchLoader,
    ConfluenceBatchReader,
    ConfluenceEvidence,
    ConfluenceLoader,
    ConfluenceMatch,
    ConfluencePattern,
    ConfluenceReader,
    ConfluenceRejected,
    ConfluenceReplay,
    ConfluenceResult,
    MergePathLoader,
    MergePathMatch,
    MergePathPattern,
    MergePathReader,
    MergePathReplay,
    RelationPattern,
    as_pattern,
    confluence_result,
    confluence_vector,
    confluence_vectors,
    find_confluences,
    query_confluence,
    run_confluence,
    select_evidences,
)
