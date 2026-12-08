"""Alternative import path for labeled training-batch delivery.

Canonical implementation: :mod:`temporalfanout.first_edge`.
"""

from .first_edge import *  # noqa: F401,F403
from .first_edge import __all__ as _FIRST_EDGE_ALL

__all__ = list(_FIRST_EDGE_ALL)
