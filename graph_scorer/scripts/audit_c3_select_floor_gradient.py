#!/usr/bin/env python3
"""Check that a real SELECT direction observation reaches the JAX encoder."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import elements
import jax
import jax.numpy as jnp
import ninjax as nj
import numpy as np

from c3_dreamerv3_graph_agent import GRAPH_NODE_WIDTH, SKILL_STATE_WIDTH, GraphEncoder


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--observation', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--direction', choices=('up', 'down'), default='up')
    args = parser.parse_args()
    keys = ('graphnodes', 'graphmask', 'graphtypes', 'graphedges', 'edgemask',
            'candidates', 'candidatevalid', 'frameage')
    with np.load(args.observation, allow_pickle=False) as saved:
        arrays = {key: np.asarray(saved[key]) for key in keys}
    spaces = {key: elements.Space(value.dtype, value.shape)
              for key, value in arrays.items()}
    encoder = GraphEncoder(spaces, units=64, layers=3, name='enc')
    node_count = len(arrays['graphmask'])
    nodes = arrays['graphnodes'].reshape(node_count, GRAPH_NODE_WIDTH)
    direction_index = -2 if args.direction == 'up' else -1
    select_nodes = np.flatnonzero(
        (arrays['graphmask'] > .5) & (arrays['graphtypes'] == 6)
        & (nodes[:, -SKILL_STATE_WIDTH + 14] > .5)
        & (nodes[:, direction_index] > .5))
    if not len(select_nodes):
        raise ValueError(f'expected a visible {args.direction} SELECT node; '
                         f'found {len(select_nodes)}')
    node_index = int(select_nodes[0])
    flat_index = node_index * GRAPH_NODE_WIDTH + GRAPH_NODE_WIDTH + direction_index
    observation = {key: jnp.asarray(value[None]) for key, value in arrays.items()}

    def encode(raw_nodes):
        current = dict(observation, graphnodes=raw_nodes)
        _, _, token = encoder({}, current, jnp.zeros((1,), bool), training=False)
        return token

    pure = nj.pure(encode)
    raw = observation['graphnodes']
    params, base = pure({}, raw, seed=0, create=True)
    gradient = jax.grad(
        lambda value: pure(params, value, seed=0)[1].sum())(raw)
    changed = raw.at[0, flat_index].set(0.)
    _, altered = pure(params, changed, seed=0)
    result = dict(node_width=GRAPH_NODE_WIDTH, select_node_index=node_index,
                  direction=args.direction,
                  direction_feature=float(nodes[node_index, direction_index]),
                  encoder_output_delta=float(jnp.linalg.norm(base - altered)),
                  input_gradient=float(gradient[0, flat_index]))
    if (not np.isfinite(result['input_gradient'])
            or abs(result['input_gradient']) <= 1e-10
            or result['encoder_output_delta'] <= 1e-10):
        raise AssertionError(result)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
