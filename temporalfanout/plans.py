from dataclasses import dataclass


@dataclass(frozen=True)
class Fanouts:
    sizes: tuple[int, ...]

    def __post_init__(self):
        sizes = tuple(self.sizes)
        if not sizes or any(type(size) is not int or size < 0 for size in sizes):
            raise ValueError('fanouts require at least one nonnegative integer')
        object.__setattr__(self, 'sizes', sizes)
