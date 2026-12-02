"""C³ 冻结 TaskIR v3 契约的加载器。"""
from __future__ import annotations

import hashlib
import json
import os
from typing import Any, Dict, Optional, Tuple

import yaml

_PKG_DIR = os.path.dirname(os.path.abspath(__file__))
# graph_scorer/graph_scorer/c3/task_ir/config_io.py -> graph_scorer/config/c3
CONFIG_DIR = os.path.normpath(
    os.path.join(_PKG_DIR, "..", "..", "..", "config", "c3")
)

TASKIR_V3_SCHEMA_PATH = os.path.join(CONFIG_DIR, "taskir_v3.schema.json")
SEMANTIC_ALIAS_PATH = os.path.join(CONFIG_DIR, "semantic_alias_v1.json")
PREFERENCE_PROFILES_PATH = os.path.join(CONFIG_DIR, "preference_profiles_v1.json")
COMPLETION_PREDICATES_PATH = os.path.join(CONFIG_DIR, "completion_predicates_v1.json")
KEYWORD_FALLBACK_PATH = os.path.join(CONFIG_DIR, "keyword_fallback_v1.json")
CAPABILITY_MANIFEST_PATH = os.path.join(CONFIG_DIR, "perception_capability_manifest_v1.yaml")
ROUTER_CONFIG_PATH = os.path.join(CONFIG_DIR, "semantic_perception_router_v1.yaml")

def file_sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def load_json(path: str) -> Any:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def load_taskir_v3_schema(path: Optional[str] = None) -> Tuple[Dict[str, Any], str]:
    p = path or TASKIR_V3_SCHEMA_PATH
    return load_json(p), file_sha256(p)

def load_semantic_alias(path: Optional[str] = None) -> Tuple[Dict[str, Any], str]:
    p = path or SEMANTIC_ALIAS_PATH
    cfg = load_json(p)
    if cfg.get("schema_version") != "semantic_alias_v1":
        raise ValueError("semantic alias schema_version mismatch")
    if cfg.get("frozen") is not True:
        raise ValueError("semantic alias table must be frozen")
    return cfg, file_sha256(p)


def load_preference_profiles(path: Optional[str] = None) -> Tuple[Dict[str, Any], str]:
    p = path or PREFERENCE_PROFILES_PATH
    cfg = load_json(p)
    if cfg.get("schema_version") != "preference_profiles_v1":
        raise ValueError("preference profiles schema_version mismatch")
    if cfg.get("frozen") is not True:
        raise ValueError("preference profiles must be frozen")
    profiles = cfg.get("profiles")
    if not isinstance(profiles, dict) or not profiles:
        raise ValueError("preference profiles must declare at least one profile")
    dims = cfg.get("intent_dims")
    for name, spec in profiles.items():
        intent = spec.get("intent")
        if not isinstance(intent, list) or len(intent) != len(dims):
            raise ValueError("profile %s intent must be %d-d" % (name, len(dims)))
        for value in intent:
            if not isinstance(value, (int, float)) or not (0.0 <= float(value) <= 1.0):
                raise ValueError("profile %s intent values must be in [0,1]" % name)
    return cfg, file_sha256(p)


def load_completion_predicates(path: Optional[str] = None) -> Tuple[Dict[str, Any], str]:
    p = path or COMPLETION_PREDICATES_PATH
    cfg = load_json(p)
    if cfg.get("schema_version") != "completion_predicates_v1":
        raise ValueError("completion predicates schema_version mismatch")
    if cfg.get("frozen") is not True:
        raise ValueError("completion predicates must be frozen")
    mappings = cfg.get("mappings")
    if not isinstance(mappings, list) or not mappings:
        raise ValueError("completion predicates must declare mappings")
    seen = set()
    for row in mappings:
        key = (row["target_kind"], row["operation"], row["quantifier"])
        if key in seen:
            raise ValueError("duplicate completion mapping for %s" % (key,))
        seen.add(key)
        if not row.get("predicate_id"):
            raise ValueError("completion mapping %s missing predicate_id" % (key,))
    return cfg, file_sha256(p)


def load_keyword_fallback(path: Optional[str] = None) -> Tuple[Dict[str, Any], str]:
    p = path or KEYWORD_FALLBACK_PATH
    cfg = load_json(p)
    if cfg.get("schema_version") != "keyword_fallback_v1":
        raise ValueError("keyword fallback schema_version mismatch")
    if cfg.get("frozen") is not True:
        raise ValueError("keyword fallback must be frozen")
    return cfg, file_sha256(p)


def load_capability_manifest(path: Optional[str] = None) -> Tuple[Dict[str, Any], str]:
    """Validated perception capability manifest (SEM.2).

    Fails closed when a robot declares RGB-D or grasp without the matching
    sensor registration / skill registry entries.
    """
    p = path or CAPABILITY_MANIFEST_PATH
    with open(p, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    if cfg.get("schema_version") != "perception_capability_manifest_v1":
        raise ValueError("capability manifest schema_version mismatch")
    if cfg.get("frozen") is not True:
        raise ValueError("capability manifest must be frozen")
    robots = cfg.get("robots")
    if not isinstance(robots, dict) or not robots:
        raise ValueError("capability manifest must declare robots")
    for name, robot in robots.items():
        for key in (
            "has_registered_rgbd",
            "supports_l2_structure",
            "supports_open_vocab_instance",
            "supports_dual_arm_grasp",
            "sensor_registration",
            "skill_registry",
        ):
            if key not in robot:
                raise ValueError("robot %s missing %s" % (name, key))
        if robot["supports_l2_structure"] and not robot["has_registered_rgbd"]:
            raise ValueError(
                "robot %s supports L2 structure without registered RGB-D" % name
            )
        skills = set(robot["skill_registry"])
        if robot["supports_open_vocab_instance"] and (
            "yoloe_dynamic_text_v1" not in skills or not robot["has_registered_rgbd"]
        ):
            raise ValueError(
                "robot %s declares open-vocab instance support without the "
                "yoloe skill / RGB-D registration" % name
            )
        if robot["supports_dual_arm_grasp"] and "dual_arm_grasp_chain_v1" not in skills:
            raise ValueError(
                "robot %s declares dual-arm grasp without the grasp skill" % name
            )
    return cfg, file_sha256(p)


def load_router_config(path: Optional[str] = None) -> Tuple[Dict[str, Any], str]:
    p = path or ROUTER_CONFIG_PATH
    with open(p, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    if cfg.get("schema_version") != "semantic_perception_router_v1":
        raise ValueError("router config schema_version mismatch")
    if cfg.get("frozen") is not True:
        raise ValueError("router config must be frozen")
    return cfg, file_sha256(p)
