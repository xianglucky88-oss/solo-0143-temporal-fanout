from dataclasses import dataclass


@dataclass(frozen=True)
class CSR:
    offsets: tuple[int, ...]
    times: tuple[int, ...]
    neighbors: tuple[int, ...]
    relations: tuple[object, ...] = ()

    def row(self, index):
        return self.offsets[index], self.offsets[index + 1]
