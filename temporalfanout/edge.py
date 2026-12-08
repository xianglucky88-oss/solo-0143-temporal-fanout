from dataclasses import dataclass


@dataclass(frozen=True)
class Edge:
    source: int
    neighbor: int
    time: int

    def __post_init__(self):
        if any(type(value) is not int for value in (self.source, self.neighbor, self.time)):
            raise ValueError('edge nodes and timestamps must be integers')
