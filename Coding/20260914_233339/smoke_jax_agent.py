#!/usr/bin/env python3
"""Initialize the new graph-node ABI in an isolated JAX learner process."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import elements
import numpy as np

from c3_dreamerv3_graph_agent import GraphAgent


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', type=Path, required=True)
    parser.add_argument('--frozen', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    manifest = json.loads((args.frozen/'manifest.json').read_text())
    spaces = {key: elements.Space(np.dtype(row['dtype']),tuple(row['shape']))
              for key,row in manifest['observation_spaces'].items()}
    nodes = spaces['graphmask'].shape[0]
    old_total = spaces['graphnodes'].shape[0]
    if old_total % nodes:
        raise ValueError('old graph node vector does not divide by node count')
    spaces['graphnodes'] = elements.Space(np.float32,
                                         (old_total + nodes,))
    action = manifest['action_space']
    act_space = {'plan':elements.Space(np.dtype(action['dtype']),
        tuple(action['shape']),int(action['low']),int(action['high']))}
    config = elements.Config.load(str(args.run/'config.yaml')).update(
        logdir=str(args.output),
        **{'jax.platform':'cpu','jax.prealloc':False,'jax.profiler':False})
    nested = dict(config)
    nested['jax'] = dict(config.jax)
    nested['jax']['precompile'] = False
    config = elements.Config(nested)
    agent = GraphAgent(spaces, act_space, elements.Config(
        **config.agent, logdir=config.logdir, seed=config.seed,
        jax=config.jax, batch_size=config.batch_size,
        batch_length=config.batch_length,
        replay_context=config.replay_context,
        report_length=config.report_length, replica=0, replicas=1))
    result = dict(node_count=nodes,old_node_width=old_total//nodes,
                  new_node_width=spaces['graphnodes'].shape[0]//nodes,
                  parameter_count=sum(int(value.size) for value in agent.params.values()))
    (args.output/'jax_init.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result,indent=2))


if __name__ == '__main__':
    main()
