#!/usr/bin/env python3
"""Report M2 evidence coverage and observed transitions for two Replay records."""
import argparse
import json
from pathlib import Path

import numpy as np

from graph_scorer.c3.planning.feasibility_contract import CHANNELS
from graph_scorer.c3.planning.feasibility_tensor import (
    KNOWN, LABEL, read_record, transition_supervision,
)


def audit_pair(before, after):
    transition = transition_supervision(before, after)
    previous_labels = before.arrays[LABEL]
    previous_known = before.arrays[KNOWN]
    next_labels = transition.labels
    comparable = previous_known & transition.mask
    result = {}
    for index, channel in enumerate(CHANNELS):
        pair = comparable[..., index]
        previous = previous_labels[..., index]
        current = next_labels[..., index]
        result[channel] = dict(
            next_known=int(np.count_nonzero(transition.mask[..., index])),
            known_both=int(np.count_nonzero(pair)),
            unlock=int(np.count_nonzero(pair & (previous == 0) & (current == 1))),
            lost=int(np.count_nonzero(pair & (previous == 1) & (current == 0))),
            unknown_to_known=int(np.count_nonzero(
                transition.mask[..., index] & ~previous_known[..., index])),
        )
    return dict(coverage=transition.coverage, channels=result)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("before", type=Path)
    parser.add_argument("after", type=Path)
    args = parser.parse_args()
    print(json.dumps(audit_pair(read_record(args.before), read_record(args.after)), indent=2))


if __name__ == "__main__":
    main()
