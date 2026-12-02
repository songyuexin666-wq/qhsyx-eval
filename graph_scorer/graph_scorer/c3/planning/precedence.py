from __future__ import annotations
from typing import Iterable, List
from .contracts import SpatialBindingV3

def filter_precedence_ready(bindings: Iterable[SpatialBindingV3]) -> List[SpatialBindingV3]:
    return [b for b in bindings if b.precedence_ready and b.hard_ready]
