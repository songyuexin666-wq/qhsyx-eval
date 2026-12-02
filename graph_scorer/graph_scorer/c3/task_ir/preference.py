"""Named preference profiles -> frozen 4-d intent vectors (TF.4 / T3.4).

The LLM emits a NAMED profile, never floats and never the 8-d ``w``.  A
profile resolves deterministically to the frozen 4-d intent vector (hetero
INTENT_DIMS order); the 8-d outcome weights are derived downstream by the
real IntentMixer pushforward (see w_sampler), never here.
"""
from __future__ import annotations

from typing import Any, Dict, Optional, Tuple

from graph_scorer.c3.task_ir import config_io

_PROFILES_CACHE: Optional[Tuple[Dict[str, Any], str]] = None


def _profiles() -> Tuple[Dict[str, Any], str]:
    global _PROFILES_CACHE
    if _PROFILES_CACHE is None:
        _PROFILES_CACHE = config_io.load_preference_profiles()
    return _PROFILES_CACHE


def profiles_sha() -> str:
    return _profiles()[1]


def known_profiles() -> Tuple[str, ...]:
    return tuple(sorted(_profiles()[0]["profiles"].keys()))


def resolve_profile(profile: str) -> Tuple[float, float, float, float]:
    """Frozen 4-d intent vector for a named profile (fail closed unknown)."""
    cfg, _ = _profiles()
    spec = cfg["profiles"].get(profile)
    if spec is None:
        raise ValueError(
            "unknown preference profile %r; known: %s"
            % (profile, ", ".join(known_profiles()))
        )
    intent = tuple(float(v) for v in spec["intent"])
    if len(intent) != 4:
        raise ValueError("profile %s intent must be 4-d" % profile)
    return intent  # type: ignore[return-value]


def risk_attitude_admitted(risk_attitude: str, phase1: bool = True) -> bool:
    """Phase-1 admission gate: only ``mean`` until TR.1 passes."""
    cfg, _ = _profiles()
    spec = cfg["risk_attitudes"].get(risk_attitude)
    if spec is None:
        return False
    if phase1:
        return bool(spec.get("phase1_admitted", False))
    return True
