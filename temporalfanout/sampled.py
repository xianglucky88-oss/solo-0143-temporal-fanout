from dataclasses import dataclass

from .audit import NeighborhoodAudit
from .blocks import LayerBlock
from .context import Context


@dataclass(frozen=True)
class SampledGraph:
    contexts: tuple[Context, ...]
    root_ids: tuple[int, ...]
    blocks: tuple[LayerBlock, ...]
    neighborhoods: tuple[NeighborhoodAudit, ...] = ()
    mode: str = 'uniform'

    @property
    def audit(self):
        from .audit import AuditTrail
        return AuditTrail(self)

    @property
    def event_audits(self):
        return tuple(record for block in self.blocks for record in block.event_audits)

    @property
    def probabilities(self):
        """Flat inclusion probabilities aligned with all sampled edges."""
        return tuple(probability for block in self.blocks for probability in block.probabilities)

    @property
    def inclusion_probabilities(self):
        return self.probabilities

    def records(self):
        """Flat tuple of :class:`~temporalfanout.audit.EventAudit` records."""
        return self.event_audits
