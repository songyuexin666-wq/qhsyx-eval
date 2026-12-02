#!/usr/bin/env python3
"""Write live C3 training curves and conservative convergence status.

This process only reads ``training_metrics.jsonl``.  It never changes model
weights, replay, or optimizer settings, so it can run beside a learner.
Outputs are replaced atomically and remain usable if a run is resumed and the
step counter moves backwards.
"""
from __future__ import annotations

import argparse
import csv
import html
import json
import math
import os
from pathlib import Path
import statistics
import socket
import struct
import time


FIELDS = (
    'step', 'updates', 'loss/policy', 'loss/dyn', 'loss/value', 'loss/rew',
    'bc/loss', 'bc/class_accuracy', 'bc/accuracy', 'bc/teacher_count',
    'bc/valid_teacher_fraction', 'opt/grad_norm', 'opt/update_rms',
    'imag/invalid_action_rate',
)

# Keep the report stable even when a run has not yet exercised a rare skill.
# PRESS is the planner ABI name; PRESS_BUTTON is the public report name.
SKILL_ORDER = (
    'HOLD', 'GOTO', 'OPEN', 'CLOSE', 'PRESS_BUTTON', 'PICK', 'PLACE',
    'CLIMB_STAIRS',
)


def _public_skill_name(value):
    name = str(value or 'UNKNOWN').upper()
    return 'PRESS_BUTTON' if name == 'PRESS' else name


def atomic_write(path: Path, payload: str):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(f'.{path.name}.tmp')
    temp.write_text(payload)
    os.replace(temp, path)


def _varint(value):
    value = int(value)
    output = bytearray()
    while value >= 0x80:
        output.append((value & 0x7f) | 0x80)
        value >>= 7
    output.append(value)
    return bytes(output)


def _protobuf_field(number, wire_type, payload):
    return _varint((number << 3) | wire_type) + payload


def _protobuf_bytes(number, payload):
    return _protobuf_field(number, 2, _varint(len(payload)) + payload)


def _protobuf_fixed32(number, value):
    return _protobuf_field(number, 5, struct.pack('<f', float(value)))


def _protobuf_fixed64(number, value):
    return _protobuf_field(number, 1, struct.pack('<d', float(value)))


_CRC32C_TABLE = None


def _crc32c(data):
    global _CRC32C_TABLE
    if _CRC32C_TABLE is None:
        table = []
        for index in range(256):
            value = index
            for _ in range(8):
                value = (value >> 1) ^ (0x82f63b78 if value & 1 else 0)
            table.append(value & 0xffffffff)
        _CRC32C_TABLE = table
    value = 0xffffffff
    for byte in data:
        value = _CRC32C_TABLE[(value ^ byte) & 0xff] ^ (value >> 8)
    return value ^ 0xffffffff


def _masked_crc(data):
    crc = _crc32c(data)
    return ((crc >> 15) | ((crc << 17) & 0xffffffff)) + 0xa282ead8 & 0xffffffff


class TensorBoardWriter:
    """Write scalar Event protobufs without TensorFlow or tensorboardX."""

    def __init__(self, output):
        directory = output / 'tensorboard'
        directory.mkdir(parents=True, exist_ok=True)
        filename = (f'events.out.tfevents.{int(time.time())}.'
                    f'{socket.gethostname()}.{os.getpid()}')
        self.path = directory / filename
        self.stream = self.path.open('ab')
        self.emitted_records = 0

    def write_scalar(self, tag, value, step):
        value = float(value)
        summary_value = _protobuf_bytes(1, str(tag).encode('utf-8'))
        summary_value += _protobuf_fixed32(2, value)
        summary = _protobuf_bytes(1, summary_value)
        event = _protobuf_fixed64(1, time.time())
        event += _protobuf_field(2, 0, _varint(max(0, int(step))))
        event += _protobuf_bytes(5, summary)
        length = struct.pack('<Q', len(event))
        self.stream.write(length + struct.pack('<I', _masked_crc(length)))
        self.stream.write(event + struct.pack('<I', _masked_crc(event)))

    def write_rows(self, rows, status):
        if len(rows) < self.emitted_records:
            self.emitted_records = 0
        for row in rows[self.emitted_records:]:
            step = row.get('step', row.get('_record', 0))
            for key, value in row.items():
                if key.startswith('_') or key in ('step', 'updates'):
                    continue
                if isinstance(value, bool) or not finite(value):
                    continue
                self.write_scalar(key, value, step)
            if finite(row.get('updates')):
                self.write_scalar('training/updates', row['updates'], step)
        self.emitted_records = len(rows)
        last_step = rows[-1].get('step', 0) if rows else 0
        for key, value in status.get('stable', {}).items():
            if isinstance(value, bool):
                self.write_scalar(f'monitor/{key}', int(value), last_step)
        self.stream.flush()

    def close(self):
        self.stream.close()


def load_rows(metrics: Path):
    rows = []
    segment = 0
    previous_step = None
    for line in metrics.read_text().splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        step = int(row.get('step', 0))
        if previous_step is not None and step < previous_step:
            segment += 1
        row['_segment'] = segment
        row['_record'] = len(rows)
        rows.append(row)
        previous_step = step
    return rows


def finite(value):
    try:
        return math.isfinite(float(value))
    except (TypeError, ValueError):
        return False


def summarize(rows, window):
    current_segment = rows[-1].get('_segment', 0) if rows else 0
    segment_rows = [row for row in rows
                    if row.get('_segment', 0) == current_segment]
    recent = segment_rows[-window:]
    numeric = [value for row in recent for key, value in row.items()
               if not key.startswith('_') and key not in ('step', 'updates')
               and isinstance(value, (int, float))]
    finite_all = all(finite(value) for value in numeric)

    def values(key):
        return [float(row[key]) for row in recent if key in row and finite(row[key])]

    def mean(key):
        data = values(key)
        return float(statistics.mean(data)) if data else None

    def cv(key):
        data = values(key)
        if len(data) < 2:
            return None
        average = abs(float(statistics.mean(data)))
        return float(statistics.pstdev(data) / max(average, 1e-8))

    invalid = values('imag/invalid_action_rate')
    teacher_valid = values('bc/valid_teacher_fraction')
    grad = values('opt/grad_norm')
    update = values('opt/update_rms')
    # This is deliberately a health gate, not a claim of task generalization.
    # Closed-loop holdout success remains the final acceptance criterion.
    stable = dict(
        finite_metrics=finite_all,
        no_invalid_imagined_actions=bool(invalid) and max(invalid) == 0.0,
        teacher_rows_valid=bool(teacher_valid) and min(teacher_valid) >= 1.0 - 1e-6,
        nonzero_finite_gradients=bool(grad) and all(value > 0 for value in grad),
        nonzero_finite_updates=bool(update) and all(value > 0 for value in update),
        bc_loss_cv=cv('bc/loss'),
        policy_loss_cv=cv('loss/policy'),
    )
    stable['numerically_stable'] = all(stable[key] for key in (
        'finite_metrics', 'no_invalid_imagined_actions', 'teacher_rows_valid',
        'nonzero_finite_gradients', 'nonzero_finite_updates'))
    stable['converged'] = bool(stable['numerically_stable']
                               and stable['bc_loss_cv'] is not None
                               and stable['bc_loss_cv'] <= 0.20
                               and len(recent) >= window)
    anomaly_keys = ('loss/policy', 'loss/dyn', 'loss/value', 'loss/rew',
                    'bc/loss', 'opt/grad_norm', 'opt/update_rms')
    anomalies = {}
    for key in anomaly_keys:
        data = values(key)
        if not data:
            continue
        absolute = sorted(abs(value) for value in data)
        median = statistics.median(absolute)
        percentile99 = absolute[min(len(absolute) - 1,
                                    int(len(absolute) * 0.99))]
        maximum = absolute[-1]
        anomalies[key] = dict(
            median_abs=median,
            p99_abs=percentile99,
            max_abs=maximum,
            max_to_median=(maximum / max(median, 1e-8)),
            spike=bool(len(data) >= 10 and
                       maximum > max(8.0 * max(median, 1e-8),
                                    2.0 * max(percentile99, 1e-8))))
    stable['anomaly_keys'] = [key for key, value in anomalies.items()
                              if value['spike']]
    last = rows[-1] if rows else {}
    return dict(
        schema='c3_training_monitor_v1', records=len(rows), window=len(recent),
        last_step=last.get('step'), last_updates=last.get('updates'),
        segment=last.get('_segment'), means={key: mean(key) for key in FIELDS},
        stable=stable, anomalies=anomalies,
        note=('converged is only a numerical stability signal; accept a model '
              'only after same-holdout closed-loop skill and task gates pass'))


def write_outputs(rows, output: Path, window: int, tensorboard=None):
    csv_path = output / 'training_curves.csv'
    fields = ['record', 'segment'] + list(FIELDS)
    lines = []
    import io
    stream = io.StringIO()
    writer = csv.DictWriter(stream, fieldnames=fields)
    writer.writeheader()
    for row in rows:
        writer.writerow({key: row.get('_record') if key == 'record'
                         else row.get('_segment') if key == 'segment'
                         else row.get(key) for key in fields})
    atomic_write(csv_path, stream.getvalue())
    status = summarize(rows, window)
    atomic_write(output / 'convergence_status.json',
                 json.dumps(status, indent=2, ensure_ascii=False) + '\n')
    if tensorboard is not None:
        tensorboard.write_rows(rows, status)

    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
    except Exception:
        write_svg(rows, output / 'training_curves.svg')
        atomic_write(output / 'plot_status.json',
                     json.dumps({'plot': 'svg',
                                 'reason': 'matplotlib is unavailable'}) + '\n')
        return status
    x = list(range(len(rows)))
    fig, axes = plt.subplots(2, 3, figsize=(16, 8), constrained_layout=True)
    plots = [
        (('loss/policy', 'loss/dyn', 'loss/value', 'bc/loss'), 'loss'),
        (('bc/class_accuracy', 'bc/accuracy'), 'BC accuracy'),
        (('bc/teacher_count',), 'teacher rows'),
        (('opt/grad_norm', 'opt/update_rms'), 'optimizer'),
        (('imag/invalid_action_rate',), 'invalid imagined actions'),
        (('loss/rew',), 'reward loss'),
    ]
    for axis, (keys, title) in zip(axes.flat, plots):
        for key in keys:
            data = [float(row[key]) if finite(row.get(key)) else float('nan')
                    for row in rows]
            axis.plot(x, data, label=key, linewidth=1)
        axis.set_title(title)
        axis.set_xlabel('metric record')
        axis.grid(alpha=.25)
        axis.legend(fontsize=7)
    atomic_path = output / 'training_curves.png'
    temp = atomic_path.with_name('.training_curves.png.tmp')
    fig.savefig(temp, dpi=120, format='png')
    plt.close(fig)
    os.replace(temp, atomic_path)
    return status


def skill_summary(paths):
    counts = {name: [0, 0] for name in SKILL_ORDER}
    failure_reasons = {name: {} for name in SKILL_ORDER}
    unknown = {}
    for path in paths:
        if not path.is_file():
            continue
        for line in path.read_text().splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            for receipt in row.get('receipts', {}).values():
                name = _public_skill_name(receipt.get('skill'))
                success = (receipt.get('status') != 'failed'
                           and bool(receipt.get('effect')))
                if name not in counts:
                    unknown.setdefault(name, [0, 0])
                    bucket = unknown[name]
                else:
                    bucket = counts[name]
                bucket[0 if success else 1] += 1
                if not success:
                    reason = str(receipt.get('failure_reason') or 'unspecified')
                    reasons = failure_reasons.setdefault(name, {})
                    reasons[reason] = reasons.get(reason, 0) + 1

    def item(values, name):
        trials = sum(values)
        return dict(
            observed=bool(trials),
            successes=values[0],
            failures=values[1],
            trials=trials,
            success_rate=(values[0] / trials if trials else None),
            failure_reasons=dict(sorted(failure_reasons.get(name, {}).items())),
        )

    result = {name: item(counts[name], name) for name in SKILL_ORDER}
    result.update({name: item(values, name) for name, values
                   in sorted(unknown.items())})
    return result


def write_skill_outputs(summary, output: Path):
    """Publish a human- and machine-readable skill panel beside the curves."""
    atomic_write(output / 'skill_stats.json',
                 json.dumps(dict(schema='c3_skill_stats_v2', skills=summary),
                            indent=2, ensure_ascii=False) + '\n')
    import io
    stream = io.StringIO()
    fields = ('skill', 'observed', 'successes', 'failures', 'trials',
              'success_rate', 'failure_reasons')
    writer = csv.DictWriter(stream, fieldnames=fields)
    writer.writeheader()
    for name, stats in summary.items():
        writer.writerow(dict(skill=name, observed=stats['observed'],
                             successes=stats['successes'],
                             failures=stats['failures'], trials=stats['trials'],
                             success_rate=stats['success_rate'],
                             failure_reasons=json.dumps(
                                 stats['failure_reasons'], ensure_ascii=False,
                                 sort_keys=True)))
    atomic_write(output / 'skill_stats.csv', stream.getvalue())


def _quantiles(data):
    data = sorted(float(value) for value in data)
    if not data:
        return None
    def quantile(fraction):
        position = (len(data) - 1) * fraction
        low, high = math.floor(position), math.ceil(position)
        if low == high:
            return data[low]
        return data[low] + (data[high] - data[low]) * (position - low)
    return dict(min=data[0], p01=quantile(.01), p50=quantile(.50),
                p95=quantile(.95), p99=quantile(.99), max=data[-1],
                mean=statistics.fmean(data))


def reward_audit(paths):
    rows = []
    for path in paths:
        if not path.is_file():
            continue
        for line in path.read_text().splitlines():
            if line.strip():
                rows.append(json.loads(line))
    keys = sorted({key for row in rows for key in row.get('raw', {})})
    raw = {key: _quantiles([row.get('raw', {}).get(key, 0) for row in rows])
           for key in keys}
    normalized = {
        key: _quantiles([row.get('normalized', {}).get(key, 0) for row in rows])
        for key in keys}
    contribution = {}
    for key in keys:
        contribution[key] = _quantiles([
            float(row.get('normalized', {}).get(key, 0)) *
            float(row.get('weights', {}).get(key, 0)) for row in rows])
    rewards = [row.get('reward', 0) for row in rows]
    terminal_names = ('task_completion', 'task_failure', 'skill_success',
                      'skill_failure')
    terminal_nonzero = {
        key: sum(float(row.get('raw', {}).get(key, 0)) != 0 for row in rows)
        for key in terminal_names}
    return dict(
        schema='c3_reward_audit_v1', segments=len(rows),
        reward=_quantiles(rewards), terminal_nonzero=terminal_nonzero,
        raw=raw, normalized=normalized,
        weighted_contribution=contribution,
        note=('Compare weighted contributions before changing reward weights; '
              'Dreamer return normalization is separate from these feature scales.'))


def write_svg(rows, path: Path):
    """Render dependency-free small multiples for minimal training images."""
    groups = [
        (('loss/policy', 'loss/dyn', 'loss/value', 'bc/loss'), 'loss'),
        (('bc/class_accuracy', 'bc/accuracy'), 'BC accuracy'),
        (('bc/teacher_count',), 'teacher rows'),
        (('opt/grad_norm', 'opt/update_rms'), 'optimizer'),
        (('imag/invalid_action_rate',), 'invalid imagined actions'),
        (('loss/rew',), 'reward loss'),
    ]
    width, height = 1200, 700
    panel_w, panel_h = 380, 210
    colors = ('#2563eb', '#dc2626', '#059669', '#d97706')
    chunks = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
              f'viewBox="0 0 {width} {height}">',
              '<rect width="100%" height="100%" fill="white"/>']
    for index, (keys, title) in enumerate(groups):
        left = 20 + (index % 3) * panel_w
        top = 20 + (index // 3) * panel_h
        x0, y0 = left + 42, top + 28
        plot_w, plot_h = panel_w - 58, panel_h - 52
        chunks.append(f'<rect x="{left}" y="{top}" width="{panel_w - 10}" '
                      f'height="{panel_h - 10}" fill="#fafafa" stroke="#d1d5db"/>')
        chunks.append(f'<text x="{x0}" y="{top + 17}" font-size="12" '
                      f'font-family="sans-serif">{html.escape(title)}</text>')
        chunks.append(f'<line x1="{x0}" y1="{y0 + plot_h}" x2="{x0 + plot_w}" '
                      f'y2="{y0 + plot_h}" stroke="#9ca3af"/>')
        chunks.append(f'<line x1="{x0}" y1="{y0}" x2="{x0}" y2="{y0 + plot_h}" '
                      f'stroke="#9ca3af"/>')
        for color, key in zip(colors, keys):
            values = [float(row[key]) if finite(row.get(key)) else None for row in rows]
            valid = [value for value in values if value is not None]
            if not valid:
                continue
            low, high = min(valid), max(valid)
            if high <= low:
                high = low + 1.0
            points = []
            for pos, value in enumerate(values):
                if value is None:
                    continue
                x = x0 + plot_w * pos / max(len(values) - 1, 1)
                y = y0 + plot_h * (high - value) / (high - low)
                points.append(f'{x:.1f},{y:.1f}')
            chunks.append(f'<polyline points="{" ".join(points)}" fill="none" '
                          f'stroke="{color}" stroke-width="1.4"/>')
            chunks.append(f'<text x="{x0 + 5 + (len(points) * 0)}" y="{y0 + 12 + 13 * list(keys).index(key)}" '
                          f'font-size="9" fill="{color}" font-family="sans-serif">'
                          f'{html.escape(key)}</text>')
    chunks.append('</svg>\n')
    atomic_write(path, ''.join(chunks))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--metrics', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--window', type=int, default=100)
    parser.add_argument('--interval', type=float, default=30.0)
    parser.add_argument('--skill-receipts', type=Path, action='append', default=[])
    parser.add_argument('--reward-log', type=Path, action='append', default=[])
    parser.add_argument('--once', action='store_true')
    args = parser.parse_args()
    if args.window < 2 or args.interval <= 0:
        parser.error('window must be >= 2 and interval must be positive')
    tensorboard = TensorBoardWriter(args.output)
    try:
        while True:
            if args.metrics.is_file():
                status = write_outputs(load_rows(args.metrics), args.output,
                                      args.window, tensorboard)
                if args.skill_receipts:
                    status['skill_summary'] = skill_summary(args.skill_receipts)
                    write_skill_outputs(status['skill_summary'], args.output)
                    atomic_write(args.output / 'convergence_status.json',
                                 json.dumps(status, indent=2, ensure_ascii=False) + '\n')
                if args.reward_log:
                    audit = reward_audit(args.reward_log)
                    atomic_write(args.output / 'reward_audit.json',
                                 json.dumps(audit, indent=2, ensure_ascii=False) + '\n')
                    status['reward_audit'] = {
                        'segments': audit['segments'],
                        'reward': audit['reward'],
                        'terminal_nonzero': audit['terminal_nonzero'],
                    }
                    atomic_write(args.output / 'convergence_status.json',
                                 json.dumps(status, indent=2, ensure_ascii=False) + '\n')
                print(json.dumps(status, ensure_ascii=False), flush=True)
            if args.once:
                return
            time.sleep(args.interval)
    finally:
        tensorboard.close()


if __name__ == '__main__':
    main()
