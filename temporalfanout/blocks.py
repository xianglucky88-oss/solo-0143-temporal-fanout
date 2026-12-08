from dataclasses import dataclass

from .audit import EventAudit


@dataclass(frozen=True)
class LayerBlock:
    targets: tuple[int, ...]
    offsets: tuple[int, ...]
    neighbors: tuple[int, ...]
    edge_positions: tuple[int, ...]
    # Delivery audit data, aligned one entry per flat sampled edge.
    weighted: bool = False
    probabilities: tuple[float, ...] = ()
    weights: tuple[float, ...] = ()
    event_audits: tuple[EventAudit, ...] = ()

    def row(self, index):
        start = self.offsets[index]
        end = self.offsets[index + 1]
        return self.neighbors[start:end]

    def row_probabilities(self, index):
        start = self.offsets[index]
        end = self.offsets[index + 1]
        return self.probabilities[start:end]

    @property
    def inclusion_probabilities(self):
        """Per-edge inclusion probabilities, flat and aligned with edges."""
        return self.probabilities

    def row_weights(self, index):
        start = self.offsets[index]
        end = self.offsets[index + 1]
        return self.weights[start:end]
