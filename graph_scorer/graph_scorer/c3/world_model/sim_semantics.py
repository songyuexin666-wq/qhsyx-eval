"""Deterministic noisy semantic observations derived from simulator annotations.

The simulator annotation is a training-only teacher. Policies receive delayed,
noisy instance tracks with misses and stale states, never the unmodified target
pose. Deployment can replace this adapter with the online RGB-D/YOLOE bridge
without changing the ``GlobalSemanticTrack`` graph contract.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
import math
from typing import Mapping

import numpy as np


@dataclass(frozen=True)
class SemanticNoiseConfig:
    miss_probability: float = .15
    position_std_m: float = .08
    confidence_mean: float = .85
    confidence_std: float = .08
    max_delay_segments: int = 2
    stale_after_segments: int = 8

    def validate(self):
        values = (self.miss_probability,self.position_std_m,self.confidence_mean,
                  self.confidence_std)
        if not all(math.isfinite(value) for value in values):
            raise ValueError('semantic noise values must be finite')
        if not 0 <= self.miss_probability < 1:
            raise ValueError('semantic miss probability must be in [0,1)')
        if self.position_std_m < 0 or self.confidence_std < 0:
            raise ValueError('semantic noise standard deviations must be nonnegative')
        if not 0 < self.confidence_mean <= 1:
            raise ValueError('semantic confidence mean must be in (0,1]')
        if self.max_delay_segments < 0 or self.stale_after_segments < 1:
            raise ValueError('semantic delay/stale segment limits are invalid')
        return self

    def canonical(self):
        return asdict(self)


class NoisySimulatorSemanticSensor:
    """Turn proximity-visible annotations into causal persistent instance tracks."""

    schema_version = 'c3_noisy_simulator_semantics_v1'

    def __init__(self, config: SemanticNoiseConfig):
        self.config = config.validate()
        self.reset(0)

    def reset(self, episode_seed):
        self.rng = np.random.default_rng(np.random.SeedSequence(
            [int(episode_seed),0xC353E6A]))
        self.pending = {}
        self.tracks = {}
        # Annotation instances are fixed for one episode; only reset replaces
        # their lifecycle. Refreshing a noisy measurement is not a new entity.
        self.identity_generations = {}

    @staticmethod
    def _visible_observers(target, robot_positions):
        point = np.asarray(target['position_xyz'],dtype=float)
        radius = float(target['detection_radius_m'])
        return tuple(sorted(str(robot_id) for robot_id,position in robot_positions.items()
            if abs(float(position[1])-float(point[1])) <= max(1.5,radius)
            and np.linalg.norm(np.asarray(position,dtype=float)[[0,2]]-point[[0,2]]) <= radius))

    def _measurement(self, target, segment, capture_time, observers, first_capture_time=None):
        point = np.asarray(target['position_xyz'],dtype=float)
        noise = self.rng.normal(0.,self.config.position_std_m,size=2)
        confidence = float(np.clip(self.rng.normal(
            self.config.confidence_mean,self.config.confidence_std),.05,1.))
        return dict(
            global_track_id=str(target['target_id']),
            persistent_identity=str(target['target_id']),
            identity_generation=self.identity_generations.setdefault(str(target['target_id']),0),
            kind=str(target['kind']),
            canonical_label=str(target['label']),
            target_kind=str(target['kind']),
            pose_xy=(float(point[0]+noise[0]),float(point[2]+noise[1])),
            confidence=confidence,
            first_capture_time=(float(capture_time) if first_capture_time is None
                                else float(first_capture_time)),
            last_capture_time=float(capture_time),
            last_segment=int(segment),
            observer_ids=tuple(observers),
            track_version=1)

    def observe(self, targets: Mapping, robot_positions: Mapping, *, segment, capture_time):
        """Return track dictionaries and ids newly admitted to the skill executor."""
        admitted = []
        result = []
        for target_id in sorted(targets):
            target = targets[target_id]
            required = str(target.get('requires_open_target_id', ''))
            visible = not required or bool(targets.get(required, {}).get('opened'))
            observers = (self._visible_observers(target,robot_positions)
                         if visible else ())
            detected = bool(observers) and (
                target.get('held_by') is not None
                or self.rng.random() >= self.config.miss_probability)
            track = self.tracks.get(target_id)
            if track is None and detected:
                due = self.pending.setdefault(target_id,int(segment)+int(
                    self.rng.integers(0,self.config.max_delay_segments+1)))
                if int(segment) >= due:
                    track = self._measurement(target,segment,capture_time,observers)
                    self.tracks[target_id] = track
                    self.pending.pop(target_id,None)
                    admitted.append((target_id,observers))
            elif track is not None and detected:
                cumulative = tuple(sorted(set(track['observer_ids']).union(observers)))
                track = self._measurement(target,segment,capture_time,cumulative,
                                          track['first_capture_time'])
                self.tracks[target_id] = track
            if track is None:
                continue
            age = max(0,int(segment)-int(track['last_segment']))
            status = ('ATTACHED' if target.get('held_by') is not None else
                      'LOST' if age > self.config.stale_after_segments else 'CONFIRMED')
            result.append(dict(track,status=status,age_segments=age,
                evidence_refs=(f'{self.schema_version}:{target_id}:{track["last_segment"]}',)))
        return tuple(result),tuple(admitted)
