#!/usr/bin/env python3
"""Count facility-state persistence and observed SELECT slots in a frozen set.

This uses the same facility-node mask, terminal padding rule and horizons as
GraphAgent.report. It requires only NumPy and does not load a checkpoint.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from evaluate_c3_world_model import verify_dataset


def audit(dataset: Path) -> dict:
    dataset, manifest = verify_dataset(dataset)
    burnin = int(manifest['burnin'])
    root = burnin - 1
    results = {h: dict(valid_episodes=0, facility_nodes=0,
                       root_available=0, persistence_correct=0,
                       root_consensus_nodes=0, root_consensus_correct=0,
                       idle_correct=0, state_counts=[0] * 6)
               for h in (1, 5, 10, 20)}
    select = dict(episodes=0, observed_times=0, valid_slots=0)
    select_node_fields = dict(multi_node_times=0, identical_facility_pair_times=0)
    for row in manifest['episodes']:
        with np.load(dataset / row['file'], allow_pickle=False) as data:
            mask = data['obs__graphmask']
            nodes = data['obs__graphnodes'].reshape(mask.shape[0], mask.shape[1], -1)
            types = data['obs__graphtypes']
            is_last = data['obs__is_last']
            candidatevalid = data['obs__candidatevalid']
            candidates = data['obs__candidates'].reshape(
                mask.shape[0], candidatevalid.shape[-1], 3, -1)
            # Raw graph base is 36 heterograph fields + 8 skill capabilities.
            # Preserve audits of historical 24-field frozen data while also
            # reading the new 25-field SELECT destination ABI.
            suffix = 44
            skill_width = nodes.shape[-1] - suffix
            if skill_width not in (24, 25) or candidates.shape[1] != candidatevalid.shape[-1]:
                raise ValueError('frozen graph or candidate ABI differs from report')
            for time in range(len(mask)):
                select_nodes = np.flatnonzero(
                    (mask[time] > .5) & (types[time] == 6)
                    & (nodes[time, :, suffix + 14] > .5))
                if len(select_nodes) < 2:
                    continue
                select_node_fields['multi_node_times'] += 1
                rows = nodes[time, select_nodes, suffix:suffix + skill_width]
                if any(np.array_equal(rows[left], rows[right])
                       for left in range(len(rows))
                       for right in range(left + 1, len(rows))):
                    select_node_fields['identical_facility_pair_times'] += 1
            # Facility action one-hot is NONE/CALL/SELECT at suffix+12:15.
            target_index = candidates[..., 0].astype(np.int32)
            target_select = np.take_along_axis(
                nodes[:, None, :, suffix + 14], target_index, axis=2)
            slot_select = np.any(
                (target_select > .5) & (candidates[..., 1] > .5)
                & (candidates[..., 8] > .5), axis=-1)
            slot_select &= candidatevalid > .5
            times = int(np.any(slot_select, axis=1).sum())
            select['episodes'] += int(times > 0)
            select['observed_times'] += times
            select['valid_slots'] += int(slot_select.sum())
            for horizon, result in results.items():
                target = root + horizon
                if target >= len(is_last) or np.any(is_last[root:target]):
                    continue
                result['valid_episodes'] += 1
                facility = ((mask[target] > .5) & (types[target] == 6)
                            & (nodes[target, :, suffix + 5] > .5))
                result['facility_nodes'] += int(facility.sum())
                if not np.any(facility):
                    continue
                target_state = nodes[target, :, suffix + 6:suffix + 12].argmax(-1)
                root_state = nodes[root, :, suffix + 6:suffix + 12].argmax(-1)
                result['state_counts'] = (np.asarray(result['state_counts'])
                                          + np.bincount(target_state[facility],
                                                        minlength=6)).tolist()
                # FACILITY_STATES = NONE, IDLE, DOOR_OPEN, BOARDING, MOVING, ARRIVED.
                result['idle_correct'] += int((target_state[facility] == 1).sum())
                root_facility = ((mask[root] > .5) & (types[root] == 6)
                                 & (nodes[root, :, suffix + 5] > .5))
                root_values = root_state[root_facility]
                if len(root_values) and np.all(root_values == root_values[0]):
                    # The current held-out elevator episodes each contain one
                    # facility, so its root state can predict all later nodes
                    # even when graph slots shift between observations.
                    result['root_consensus_nodes'] += int(facility.sum())
                    result['root_consensus_correct'] += int(
                        (target_state[facility] == root_values[0]).sum())
                comparable = facility & root_facility
                result['root_available'] += int(comparable.sum())
                result['persistence_correct'] += int(
                    (root_state[comparable] == target_state[comparable]).sum())
    for result in results.values():
        result['persistence_accuracy'] = (result['persistence_correct']
                                          / result['root_available']
                                          if result['root_available'] else None)
        result['root_consensus_accuracy'] = (
            result['root_consensus_correct'] / result['root_consensus_nodes']
            if result['root_consensus_nodes'] else None)
        result['idle_accuracy'] = (result['idle_correct'] / result['facility_nodes']
                                   if result['facility_nodes'] else None)
        if result['facility_nodes']:
            result['best_constant_class'] = int(np.argmax(result['state_counts']))
            result['best_constant_accuracy'] = (
                max(result['state_counts']) / result['facility_nodes'])
    return dict(schema='c3_frozen_facility_persistence_audit',
                frozen_sha256=manifest['frozen_sha256'],
                burnin=burnin, facility_horizons={f'h{h}': value for h, value in results.items()},
                observed_select=select,
                select_node_fields=select_node_fields)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset', type=Path, required=True)
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    result = audit(args.dataset)
    payload = json.dumps(result, indent=2, ensure_ascii=False) + '\n'
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(payload)
    print(payload, end='')


if __name__ == '__main__':
    main()
