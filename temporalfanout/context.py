from dataclasses import dataclass


@dataclass(frozen=True)
class Context:
    node: int
    cutoff: int

    def __post_init__(self):
        if type(self.node) is not int or type(self.cutoff) is not int:
            raise ValueError('context node and cutoff must be integers')
