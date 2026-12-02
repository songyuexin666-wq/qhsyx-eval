"""Canonical JSON encoding and SHA identities for the C3 pipeline.

Every value object in TaskIR/world-state derives its identity from canonical
bytes: ``json.dumps(sort_keys=True, separators=(",", ":"),
ensure_ascii=False, allow_nan=False)``.  No NaN/Infinity may ever enter a
canonical body (fail closed); key order is irrelevant by construction.
"""
from __future__ import annotations

import hashlib
import json
from typing import Any


def canonical_json_bytes(obj: Any) -> bytes:
    """Deterministic canonical JSON bytes of ``obj``.

    Raises ValueError on NaN/Infinity (allow_nan=False) so a corrupt float
    can never silently enter an identity hash.
    """
    return json.dumps(
        obj,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    ).encode("utf-8")


def canonical_sha256(obj: Any) -> str:
    """sha256 hex digest of the canonical JSON bytes of ``obj``."""
    return hashlib.sha256(canonical_json_bytes(obj)).hexdigest()


def sha256_hex(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def tagged_sha256(tag: str, obj: Any) -> str:
    """sha256 over ``tag || ':' || canonical_json(obj)``.

    The tag namespaces identities so bodies of different object kinds can
    never collide into the same id (e.g. a route row body can never hash to
    a patch id even with identical content).
    """
    body = tag.encode("utf-8") + b":" + canonical_json_bytes(obj)
    return hashlib.sha256(body).hexdigest()
