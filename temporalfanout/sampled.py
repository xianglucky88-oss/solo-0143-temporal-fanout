from dataclasses import dataclass
from .blocks import LayerBlock
from .context import Context


@dataclass(frozen=True)
class SampledGraph:
    contexts: tuple[Context, ...]
    root_ids: tuple[int, ...]
    blocks: tuple[LayerBlock, ...]
    event_ids: tuple = None
