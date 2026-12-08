from dataclasses import dataclass


@dataclass(frozen=True)
class LayerBlock:
    targets: tuple[int, ...]
    offsets: tuple[int, ...]
    neighbors: tuple[int, ...]
    edge_positions: tuple[int, ...]

    def row(self, index):
        start = self.offsets[index]
        end = self.offsets[index + 1]
        return self.neighbors[start:end]
