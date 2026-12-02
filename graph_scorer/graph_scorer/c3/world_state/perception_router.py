"""SemanticPerceptionRouter (world-state / SEM.2): L2 always-on + conditional YOLOE.

Reads ONLY TaskIR's validated ``PerceptionRequirement_v1`` and the frozen
``perception_capability_manifest_v1``; never parses raw NL, never switches
on embodiment strings / w / candidate scores / model outputs.

* L2 structural sensing is scheduled for EVERY alive RGB-D-registered robot
  (low-frequency / event keyframes, latest_frame_wins, bounded queue);
* YOLOE is dispatched ONLY when ``object_semantics_enabled`` is true AND
  the robot supports open-vocab instances; Go2/wheeled call count must be
  exactly 0;
* content contract vs request identity are separate hashes:

    inference_request_contract_sha256 = H(query_prompt_sha,
        query_set_generation, search_epoch, perception_route_generation,
        model/checkpoint, preprocess, threshold, calibration, route)
    inference_request_id = H(contract_sha, robot_id, camera_id, frame_id,
        capture_time, perception_route_generation)

* evidence may fuse only when the timing chain holds:
  capture <= arrival <= ready <= delivery <= cutoff.
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

from graph_scorer.c3.canonical import canonical_sha256, tagged_sha256
from graph_scorer.c3.task_ir import config_io
from graph_scorer.c3.task_ir.types import PerceptionRequirement_v1
from graph_scorer.c3.world_state.semantic_reducer import SemanticQueryRuntimeStateReducer

DROP_REASONS: Tuple[str, ...] = (
    "capability_unsupported",
    "network_unavailable",
    "sensor_no_sample",
    "model_contract_rejected",
    "queue_expired",
    "route_generation_stale",
    "latest_only_evicted",
    "switch_off",
    "calibration_rejected",
)


class SemanticPerceptionRouter:
    def __init__(
        self,
        manifest: Optional[Dict[str, Any]] = None,
        router_cfg: Optional[Dict[str, Any]] = None,
    ) -> None:
        if manifest is None:
            manifest, _ = config_io.load_capability_manifest()
        if router_cfg is None:
            router_cfg, _ = config_io.load_router_config()
        self.manifest = manifest
        self.router_cfg = router_cfg
        self.manifest_sha = config_io.file_sha256(config_io.CAPABILITY_MANIFEST_PATH)
        self.router_config_sha = config_io.file_sha256(config_io.ROUTER_CONFIG_PATH)
        self.drop_log: List[Dict[str, Any]] = []
        self.l2_dispatches: List[Dict[str, Any]] = []
        self.yoloe_dispatches: List[Dict[str, Any]] = []

    # -- capability queries --------------------------------------------------
    def _embodiment_of(self, robot_id: str, roster: Optional[Dict[str, str]]) -> str:
        """Resolve robot_id -> embodiment via the roster; fall back to the
        robot_id itself when it is already an embodiment key (tests)."""
        if roster and robot_id in roster:
            return roster[robot_id]
        return robot_id

    def robot_supports_open_vocab(
        self, robot_id: str, roster: Optional[Dict[str, str]] = None
    ) -> bool:
        robot = self.manifest["robots"].get(self._embodiment_of(robot_id, roster))
        return bool(robot and robot["supports_open_vocab_instance"])

    def robot_supports_l2(
        self, robot_id: str, roster: Optional[Dict[str, str]] = None
    ) -> bool:
        robot = self.manifest["robots"].get(self._embodiment_of(robot_id, roster))
        return bool(
            robot and robot["has_registered_rgbd"] and robot["supports_l2_structure"]
        )

    # -- contracts -----------------------------------------------------------
    def inference_request_contract_sha(
        self,
        requirement: PerceptionRequirement_v1,
        reducer: SemanticQueryRuntimeStateReducer,
        model_sha: str,
        preprocess_sha: str,
        threshold: float,
        calibration_sha: str,
    ) -> str:
        st = reducer.state
        body = {
            "query_prompt_sha256": requirement.query_prompt_sha256,
            "query_set_generation": st.query_set_generation,
            "search_epoch": st.search_epoch,
            "perception_route_generation": st.perception_route_generation,
            "model_checkpoint_sha256": model_sha,
            "preprocess_sha256": preprocess_sha,
            "threshold": float(threshold),
            "calibration_sha256": calibration_sha,
            "route": "yoloe_dynamic_text_v1",
        }
        return canonical_sha256(body)

    def inference_request_id(
        self,
        contract_sha: str,
        robot_id: str,
        camera_id: str,
        frame_id: str,
        capture_time: float,
        reducer: SemanticQueryRuntimeStateReducer,
    ) -> str:
        body = {
            "contract_sha256": contract_sha,
            "robot_id": robot_id,
            "camera_id": camera_id,
            "frame_id": frame_id,
            "capture_time": float(capture_time),
            "perception_route_generation": reducer.state.perception_route_generation,
        }
        return tagged_sha256("inference_request", body)

    # -- scheduling ------------------------------------------------------------
    def schedule(
        self,
        alive_robot_ids: List[str],
        requirement: PerceptionRequirement_v1,
        reducer: SemanticQueryRuntimeStateReducer,
        decision_tick: int,
        frames: Optional[Dict[str, str]] = None,
        roster: Optional[Dict[str, str]] = None,
    ) -> Dict[str, Any]:
        """Produce L2 (all) + YOLOE (conditional) dispatch decisions.

        ``frames`` maps robot_id -> frame_id available at this boundary.
        ``roster`` maps robot_id -> embodiment key of the capability
        manifest (routing reads the manifest, never embodiment name strings
        embedded elsewhere).  Returns a summary dict; dispatch lists are
        also accumulated for audit.  YOLOE for non-capable robots is never
        emitted; when the switch is off, YOLOE dispatch count is exactly 0.
        """
        frames = frames or {}
        drop_start = len(self.drop_log)
        l2_rows: List[Dict[str, Any]] = []
        yoloe_rows: List[Dict[str, Any]] = []
        for robot_id in sorted(alive_robot_ids):
            if not self.robot_supports_l2(robot_id, roster):
                self.drop_log.append(
                    {"robot_id": robot_id, "model": "l2", "reason": "capability_unsupported"}
                )
                continue
            frame_id = frames.get(robot_id)
            if not frame_id:
                self.drop_log.append(
                    {"robot_id": robot_id, "model": "l2", "reason": "sensor_no_sample"}
                )
                continue
            row = {
                "robot_id": robot_id,
                "model": "efficientvit_l2",
                "decision_tick": decision_tick,
                "frame_id": frame_id,
                "policy": "low_frequency_event_keyframes_latest_frame_wins",
                "router_config_sha256": self.router_config_sha,
                "capability_manifest_sha256": self.manifest_sha,
            }
            l2_rows.append(row)
            self.l2_dispatches.append(row)

        if reducer.yoloe_admission_allowed() and requirement.open_vocab_required:
            budget = int(
                self.router_cfg.get("scheduling", {}).get(
                    "yoloe_admission_budget_per_decision", 4
                )
            )
            for robot_id in sorted(alive_robot_ids):
                if len(yoloe_rows) >= budget:
                    break
                if not self.robot_supports_open_vocab(robot_id, roster):
                    self.drop_log.append(
                        {
                            "robot_id": robot_id,
                            "model": "yoloe",
                            "reason": "capability_unsupported",
                        }
                    )
                    continue
                frame_id = frames.get(robot_id)
                if not frame_id:
                    self.drop_log.append(
                        {
                            "robot_id": robot_id,
                            "model": "yoloe",
                            "reason": "sensor_no_sample",
                        }
                    )
                    continue
                row = {
                    "robot_id": robot_id,
                    "model": "yoloe_26m_seg",
                    "decision_tick": decision_tick,
                    "frame_id": frame_id,
                    "prompt_mode": "dynamic_text",
                    "query_prompt_sha256": requirement.query_prompt_sha256,
                    "query_set_generation": reducer.state.query_set_generation,
                    "search_epoch": reducer.state.search_epoch,
                    "perception_route_generation": reducer.state.perception_route_generation,
                    "router_config_sha256": self.router_config_sha,
                    "capability_manifest_sha256": self.manifest_sha,
                }
                yoloe_rows.append(row)
                self.yoloe_dispatches.append(row)
        else:
            for robot_id in sorted(alive_robot_ids):
                if self.robot_supports_open_vocab(robot_id, roster):
                    self.drop_log.append(
                        {"robot_id": robot_id, "model": "yoloe", "reason": "switch_off"}
                    )

        return {
            "decision_tick": decision_tick,
            "object_semantics_enabled": reducer.object_semantics_enabled(),
            "l2_dispatch_count": len(l2_rows),
            "yoloe_dispatch_count": len(yoloe_rows),
            "l2": l2_rows,
            "yoloe": yoloe_rows,
            "drops": self.drop_log[drop_start:],
        }

    # -- evidence admission ----------------------------------------------------
    def admit_evidence(
        self,
        capture_time: float,
        arrival_time: float,
        ready_time: float,
        delivery_time: float,
        cutoff: float,
    ) -> bool:
        """Timing-chain gate; late evidence never fuses into current belief."""
        return (
            capture_time <= arrival_time <= ready_time <= delivery_time <= cutoff
        )
