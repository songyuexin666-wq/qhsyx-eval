"""Low-overhead component timers for an isolated Habitat worker benchmark.

This factory wraps the original environment without changing its observations,
actions, scene, physics settings, or receipt code. It is loaded only by a
diagnostic worker spec; formal releases keep their immutable factory.
"""
from __future__ import annotations

from collections import defaultdict
import json
from pathlib import Path
import time

from c3_dreamerv3_habitat_env import make_env as make_original_env


class _Meter:
    def __init__(self):
        self.seconds = defaultdict(float)
        self.calls = defaultdict(int)

    def wrap(self, owner, method, name):
        original = getattr(owner, method)

        def timed(*args, **kwargs):
            start = time.perf_counter()
            try:
                return original(*args, **kwargs)
            finally:
                self.seconds[name] += time.perf_counter() - start
                self.calls[name] += 1

        setattr(owner, method, timed)


class _SimProxy:
    def __init__(self, sim, meter):
        self._sim = sim
        self._meter = meter

    def __getattr__(self, name):
        original = getattr(self._sim, name)
        if name not in ('step_physics', 'get_sensor_observations'):
            return original

        def timed(*args, **kwargs):
            start = time.perf_counter()
            try:
                return original(*args, **kwargs)
            finally:
                key = ('physics' if name == 'step_physics' else 'rgbd_render')
                self._meter.seconds[key] += time.perf_counter() - start
                self._meter.calls[key] += 1

        return timed


class _AgentProxy:
    def __init__(self, agent, meter):
        self._agent = agent
        self._meter = meter

    def __getattr__(self, name):
        original = getattr(self._agent, name)
        if name != 'act':
            return original

        def timed(*args, **kwargs):
            start = time.perf_counter()
            try:
                return original(*args, **kwargs)
            finally:
                self._meter.seconds['agent_act'] += time.perf_counter() - start
                self._meter.calls['agent_act'] += 1

        return timed


def make_profiled_env(**kwargs):
    env = make_original_env(**kwargs)
    provider = env.provider
    meter = _Meter()
    output = Path(kwargs['output']) / 'component_timing.jsonl'
    original_reset = provider.reset

    def reset(*args, **kw):
        result = original_reset(*args, **kw)
        provider.sim = _SimProxy(provider.sim, meter)
        provider.agents = {
            robot: _AgentProxy(agent, meter)
            for robot, agent in provider.agents.items()}
        return result

    provider.reset = reset
    for method in ('execute', 'observe', 'capture',
                   '_observe_frontier_arrivals',
                   '_commit_high_level_route_endpoints'):
        meter.wrap(provider, method, method)
    meter.wrap(env, '_observation', 'encode_observation')
    original_step = env.step

    def step(action):
        before_seconds = dict(meter.seconds)
        before_calls = dict(meter.calls)
        start = time.perf_counter()
        result = original_step(action)
        elapsed = time.perf_counter() - start
        seconds = {key: round(value-before_seconds.get(key, 0.), 6)
                   for key, value in meter.seconds.items()
                   if value != before_seconds.get(key, 0.)}
        calls = {key: value-before_calls.get(key, 0)
                 for key, value in meter.calls.items()
                 if value != before_calls.get(key, 0)}
        output.parent.mkdir(parents=True, exist_ok=True)
        with output.open('a') as stream:
            stream.write(json.dumps(dict(
                wall_seconds=round(elapsed, 6),
                reset=bool(action.get('reset', False)),
                segment=getattr(provider, 'segment', None),
                seconds=seconds, calls=calls)) + '\n')
        return result

    env.step = step
    return env
