#!/usr/bin/env python3
"""Summarize GPU kernel time from a JAX trace JSON without loading it all in RAM."""
from __future__ import annotations

import argparse
from collections import defaultdict
import gzip
import json
from pathlib import Path


def events(path):
    opener = gzip.open if str(path).endswith('.gz') else open
    decoder = json.JSONDecoder()
    with opener(path, 'rt') as stream:
        buffer = ''
        marker = '"traceEvents":['
        while marker not in buffer:
            block = stream.read(1 << 20)
            if not block:
                raise ValueError('traceEvents array not found')
            buffer += block
        index = buffer.index(marker) + len(marker)
        while True:
            if index > (1 << 20):
                buffer = buffer[index:]
                index = 0
            while index < len(buffer) and buffer[index] in ', \n\r\t':
                index += 1
            if index < len(buffer) and buffer[index] == ']':
                return
            try:
                item, index = decoder.raw_decode(buffer, index)
            except json.JSONDecodeError:
                block = stream.read(1 << 20)
                if not block:
                    raise ValueError('incomplete trace event')
                buffer = buffer[index:] + block
                index = 0
                continue
            yield item


def summarize(path):
    gpu_pids = set()
    by_name = defaultdict(lambda: [0, 0., 0.])
    count = total_us = 0
    first_us = last_us = None
    for item in events(path):
        if item.get('ph') == 'M' and item.get('name') == 'process_name':
            if item.get('args', {}).get('name', '').startswith('/device:GPU'):
                gpu_pids.add(item['pid'])
        elif item.get('ph') == 'X' and item.get('pid') in gpu_pids:
            count += 1
            name = item.get('name', '')
            duration = float(item.get('dur', 0))
            timestamp = float(item.get('ts', 0))
            total_us += duration
            first_us = min(first_us, timestamp) if first_us is not None else timestamp
            end = timestamp + duration
            last_us = max(last_us, end) if last_us is not None else end
            values = by_name[name]
            values[0] += 1
            values[1] += duration
            values[2] = max(values[2], duration)
    top = sorted(by_name.items(), key=lambda pair: pair[1][1], reverse=True)
    return dict(source=str(path), gpu_event_count=count,
                gpu_event_sum_seconds=total_us / 1e6,
                gpu_trace_span_seconds=((last_us or 0)-(first_us or 0)) / 1e6,
                unique_gpu_kernel_names=len(by_name),
                top_gpu_kernels=[dict(name=name, count=values[0],
                    total_seconds=values[1]/1e6,
                    mean_microseconds=values[1]/values[0],
                    max_microseconds=values[2],
                    event_time_fraction=values[1]/total_us if total_us else 0.)
                    for name, values in top[:50]])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('trace', type=Path)
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    summary = summarize(args.trace)
    content = json.dumps(summary, indent=2) + '\n'
    if args.output:
        args.output.write_text(content)
    print(content)


if __name__ == '__main__':
    main()
