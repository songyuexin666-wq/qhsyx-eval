from __future__ import annotations
import dataclasses
import hashlib
import json
from enum import Enum
from typing import Any

def _normalize(obj: Any) -> Any:
    if dataclasses.is_dataclass(obj):
        obj = dataclasses.asdict(obj)
    if isinstance(obj, Enum):
        return obj.value
    if hasattr(obj, "tolist") and callable(obj.tolist):
        return _normalize(obj.tolist())
    if hasattr(obj, "item") and callable(obj.item):
        try:
            return _normalize(obj.item())
        except (TypeError, ValueError):
            pass
    if isinstance(obj, dict):
        return {str(k): _normalize(v) for k, v in sorted(obj.items(), key=lambda kv: str(kv[0]))}
    if isinstance(obj, (list, tuple)):
        return [_normalize(v) for v in obj]
    if isinstance(obj, (set, frozenset)):
        return sorted(_normalize(v) for v in obj)
    return obj

def canonical_bytes(obj: Any) -> bytes:
    payload = _normalize(obj)
    return json.dumps(
        payload,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    ).encode("utf-8")

def sha256_hex(obj: Any) -> str:
    return hashlib.sha256(canonical_bytes(obj)).hexdigest()
