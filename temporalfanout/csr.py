from dataclasses import dataclass


@dataclass(frozen=True)
class CSR:
    offsets: tuple[int, ...]
    times: tuple[int, ...]
    neighbors: tuple[int, ...]
    event_ids: tuple[object, ...] | None = None

    def row(self, index):
        return self.offsets[index], self.offsets[index + 1]
