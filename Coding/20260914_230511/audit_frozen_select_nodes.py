#!/usr/bin/env python3
"""Count exact SELECT node collisions in frozen numeric observations."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


def audit(dataset):
    manifest = json.loads((dataset / 'manifest.json').read_text())
    counts = dict(multi_select_frames=0, identical_facility_frames=0,
                  identical_base_frames=0, identical_full_node_frames=0)
    for episode in manifest['episodes']:
        with np.load(dataset / episode['file'], allow_pickle=False) as data:
            mask = data['obs__graphmask']
            nodes = data['obs__graphnodes'].reshape(mask.shape[0], mask.shape[1], -1)
            types = data['obs__graphtypes']
            suffix = nodes.shape[-1] - 24
            for frame in range(len(mask)):
                select = np.flatnonzero((mask[frame] > .5) & (types[frame] == 6)
                    & (nodes[frame, :, suffix + 14] > .5))
                if len(select) < 2:
                    continue
                counts['multi_select_frames'] += 1
                pairs = [(left, right) for index, left in enumerate(select)
                         for right in select[index + 1:]]
                for key, window in (
                        ('identical_facility_frames', slice(suffix, None)),
                        ('identical_base_frames', slice(None, suffix)),
                        ('identical_full_node_frames', slice(None))):
                    counts[key] += int(any(np.array_equal(
                        nodes[frame, left, window], nodes[frame, right, window])
                        for left, right in pairs))
    return dict(dataset=str(dataset), counts=counts)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    result = audit(args.dataset)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
