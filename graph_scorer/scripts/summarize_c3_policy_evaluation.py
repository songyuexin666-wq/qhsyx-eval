#!/usr/bin/env python3
"""Aggregate sharded C3 closed-loop evaluation outputs."""
from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
import statistics


def wilson_interval(successes: int, trials: int, z: float = 1.96):
    """Return a finite 95% binomial interval, including at 0% and 100%."""
    if trials <= 0:
        return None
    n = float(trials)
    p = float(successes) / n
    denominator = 1.0 + z * z / n
    center = (p + z * z / (2.0 * n)) / denominator
    radius = z * ((p * (1.0 - p) / n + z * z / (4.0 * n * n)) ** .5) / denominator
    return [max(0.0, center - radius), min(1.0, center + radius)]


def load_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text().splitlines() if line]


def summarize(root: Path, expected_episodes: int) -> dict:
    shards = sorted(root.glob('episode_*/report.json'),
                    key=lambda path: int(path.parent.name.split('_')[-1]))
    if len(shards) != expected_episodes:
        raise ValueError(
            f'expected {expected_episodes} reports, found {len(shards)}')

    reports = [json.loads(path.read_text()) for path in shards]
    contract_fields = ('schema', 'method', 'action_selection', 'policy_platform',
                       'policy_impl_sha256', 'checkpoint_id',
                       'checkpoint_agent_sha256', 'frozen_sha256')
    v2 = 'discount_gamma' in reports[0]
    if v2:
        contract_fields += ('discount_gamma', 'config_sha256', 'code_commit', 'code_sha256')
    contract = {field: reports[0].get(field) for field in contract_fields}
    for report in reports:
        if (('discount_gamma' in report) != v2
                or any(report.get(field) != contract[field] for field in contract_fields)):
            raise ValueError('evaluation shards use different policy contracts')

    episodes = [episode for report in reports for episode in report['episodes']]
    if v2:
        def checkpoint_identity(value):
            if contract['method'] == 'priority':
                if value is not None:
                    raise ValueError('priority checkpoint evidence must be null')
                return None
            keys = ('id', 'agent_sha256', 'config_sha256')
            if not isinstance(value, dict) or any(not value.get(key) for key in keys):
                raise ValueError('actor checkpoint evidence is missing or incomplete')
            return {key: value[key] for key in keys}
        expected_checkpoint = checkpoint_identity(reports[0].get('checkpoint'))
        for report in reports:
            checkpoint = checkpoint_identity(report.get('checkpoint'))
            if (report.get('checkpoint_id') != (checkpoint['id'] if checkpoint else None)
                    or report.get('checkpoint_agent_sha256') != (
                        checkpoint['agent_sha256'] if checkpoint else None)):
                raise ValueError('report checkpoint evidence differs from top-level contract')
            if checkpoint != expected_checkpoint:
                raise ValueError('evaluation shards use different checkpoint evidence')
            for episode in report['episodes']:
                if (episode.get('schema') != 'episode_metrics_v2'
                        or episode.get('discount_gamma') != contract['discount_gamma']
                        or episode.get('frozen_sha256') != contract['frozen_sha256']
                        or any(episode.get(field) != report.get(field)
                               for field in ('config_sha256', 'code_commit', 'code_sha256'))
                        or checkpoint_identity(episode.get('checkpoint')) != expected_checkpoint):
                    raise ValueError('episode v2 evidence differs from report contract')
    indices = [int(episode['index']) for episode in episodes]
    if sorted(indices) != list(range(expected_episodes)):
        raise ValueError(f'episode indices are incomplete or duplicated: {indices}')

    actions = []
    skill_rows = []
    for report_path in shards:
        episode_root = report_path.parent
        actions.extend(load_jsonl(episode_root / 'actions.jsonl'))
        skill_rows.extend(load_jsonl(
            episode_root / 'habitat' / 'worker_000' / 'skill_receipts.jsonl'))

    legal_select = [row for row in actions
                    if row['candidate_audit']['select_slots']]
    selected_select = [row for row in legal_select
                       if row['plan_slot'] in
                       row['candidate_audit']['select_slots']]
    legal_call = [row for row in actions if row['candidate_audit']['call_slots']]
    selected_call = [row for row in legal_call
                     if row['plan_slot'] in row['candidate_audit']['call_slots']]
    margins = [float(row['ranking']['select_margin']) for row in legal_select
               if row.get('ranking') and
               row['ranking']['select_margin'] is not None]
    decoder_rows = [row['ranking']['select_decoder_logits']
                    for row in legal_select if row.get('ranking')]
    decoder_logits = [float(value) for row in decoder_rows
                      for value in row.values()]

    skills = Counter()
    effects = Counter()
    failures = Counter()
    transitions = []
    for row in skill_rows:
        for receipt in row['receipts'].values():
            success = (receipt.get('status') != 'failed'
                       and bool(receipt.get('effect')))
            skills[f"{receipt.get('skill')}:{'success' if success else 'failed'}"] += 1
            if receipt.get('effect'):
                effects[receipt['effect']] += 1
            if not success:
                failures[receipt.get('failure_reason', '')] += 1
            if receipt.get('effect') == 'shared_elevator_floor_transition':
                transitions.append(dict(
                    episode_id=row['episode_id'], segment=int(row['segment']),
                    departure_floor=int(receipt['departure_floor']),
                    arrival_floor=int(receipt['arrival_floor'])))

    skill_summary = {}
    for name in sorted({key.rsplit(':', 1)[0] for key in skills}):
        success = int(skills.get(f'{name}:success', 0))
        failed = int(skills.get(f'{name}:failed', 0))
        trials = success + failed
        skill_summary[name] = dict(
            successes=success, trials=trials,
            success_rate=(success / trials if trials else None),
            ci95=wilson_interval(success, trials))

    def mean(field: str) -> float:
        return float(statistics.mean(float(row[field]) for row in episodes))

    independence = reports[0].get('independence')
    extra = {}
    if v2:
        extra = dict(mean_discounted_return=mean('discounted_return'),
                     mean_undiscounted_return=mean('undiscounted_return'))
        if all('physical_totals' in row for row in episodes):
            extra['physical_totals'] = {key: sum(row['physical_totals'][key] for row in episodes)
                                       for key in ('time_s', 'collision_count', 'energy_wh')}
    return dict(
        **contract, **extra,
        independence=independence,
        episode_count=len(episodes),
        completed_episodes=sum(bool(row['task_complete']) for row in episodes),
        completion_rate=float(statistics.mean(
            bool(row['task_complete']) for row in episodes)),
        completion_ci95=wilson_interval(
            sum(bool(row['task_complete']) for row in episodes), len(episodes)),
        total_decision_steps=sum(int(row['steps']) for row in episodes),
        decision_steps=dict(
            mean=float(statistics.mean(int(row['steps']) for row in episodes)),
            median=float(statistics.median(int(row['steps']) for row in episodes)),
            max=max(int(row['steps']) for row in episodes)),
        mean_coverage_fraction=mean('coverage_fraction'),
        mean_minimum_floor_coverage_fraction=mean(
            'minimum_floor_coverage_fraction'),
        mean_return=mean('return_'),
        failure_reasons=dict(Counter(
            row['failure_reason'] for row in episodes if row['failure_reason'])),
        select_audit=dict(
            legal_decision_times=len(legal_select),
            legal_slots=sum(len(row['candidate_audit']['select_slots'])
                            for row in legal_select),
            selected_times=len(selected_select),
            selected_fraction=(len(selected_select) / len(legal_select)
                               if legal_select else None),
            decoder_positive_times=sum(
                any(float(value) > 0 for value in row.values())
                for row in decoder_rows),
            decoder_positive_slots=sum(value > 0 for value in decoder_logits),
            decoder_slot_count=len(decoder_logits),
            decoder_mean_logit=(float(statistics.mean(decoder_logits))
                                if decoder_logits else None),
            selected_minus_best_select_margin_min=(min(margins)
                                                   if margins else None),
            selected_minus_best_select_margin_median=(statistics.median(margins)
                                                      if margins else None),
            selected_minus_best_select_margin_mean=(statistics.mean(margins)
                                                    if margins else None),
            selected_minus_best_select_margin_max=(max(margins)
                                                   if margins else None)),
        call_audit=dict(legal_decision_times=len(legal_call),
                        selected_times=len(selected_call)),
        skills=dict(sorted(skills.items())), skill_summary=skill_summary,
        effects=dict(sorted(effects.items())),
        skill_failures=dict(sorted(failures.items())),
        elevator_transitions=transitions,
        episodes=sorted(episodes, key=lambda row: int(row['index'])))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--expected-episodes', type=int, default=10)
    parser.add_argument('--require-independent', action='store_true',
                        help='reject reports without a verified holdout audit')
    args = parser.parse_args()
    result = summarize(args.root, args.expected_episodes)
    if (args.require_independent and
            (result.get('independence') or {}).get('status') != 'verified'):
        raise ValueError('reports have no verified independent holdout audit')
    args.output.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(result, indent=2, ensure_ascii=False) + '\n'
    args.output.write_text(payload)
    print(payload, end='')


if __name__ == '__main__':
    main()
