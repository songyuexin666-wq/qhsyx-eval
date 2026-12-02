#!/usr/bin/env python3
"""Read-only summary of recorded C3 closed-loop evaluation trajectories."""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path


def rows(path):
    if not path.exists():
        return []
    return [json.loads(line) for line in path.open() if line.strip()]


def summarize(directory):
    report = json.loads((directory / 'report.json').read_text())
    habitat = directory / 'habitat' / 'worker_000'
    reward_by_id = defaultdict(list)
    for row in rows(habitat / 'segment_rewards.jsonl'):
        reward_by_id[row['episode_id']].append(row)
    skill_by_id = defaultdict(list)
    for row in rows(habitat / 'skill_receipts.jsonl'):
        skill_by_id[row['episode_id']].append(row)
    trace_by_id = defaultdict(list)
    for path in (habitat / 'episodes').glob('*/transitions.jsonl'):
        for row in rows(path):
            trace_by_id[row['episode_id']].append(row)
    result = []
    for episode in report['episodes']:
        index = episode['index']
        # Evaluation reset order matches the report's chronological order.
        episode_id = list(reward_by_id)[index - report['episodes'][0]['index']]
        rewards = sorted(reward_by_id[episode_id], key=lambda row: row['segment'])
        transitions = sorted(trace_by_id[episode_id], key=lambda row: row['segment'])
        actions = Counter()
        hold = 0
        for transition in transitions:
            controls = transition['plan']['controls']
            arms = [control['arm'] for control in controls]
            actions.update(arms)
            hold += all(arm == 'HOLD' for arm in arms)
        skills, failures = Counter(), Counter()
        effects = []
        for row in skill_by_id[episode_id]:
            for receipt in row['receipts'].values():
                skills[receipt['skill']] += 1
                if receipt.get('effect'):
                    effects.append(dict(step=row['segment'], skill=receipt['skill'],
                                        target=receipt.get('target_id'),
                                        effect=receipt['effect'],
                                        moved_robots=receipt.get('moved_robots')))
                else:
                    failures[(receipt['skill'], receipt.get('failure_reason', ''))] += 1
        first_floor95 = next((r['segment'] for r in rewards if
            all(value >= .95 for value in r['floor_coverage_fraction'].values())), None)
        progress = [dict(step=r['segment'], fraction=r['raw']['task_progress'])
                    for r in rewards if r['raw']['task_progress'] > 0]
        result.append(dict(index=index, scene=episode['scene_id'],
                           steps=episode['steps'], complete=episode['task_complete'],
                           failure=episode['failure_reason'],
                           final_floors=rewards[-1]['floor_coverage_fraction'],
                           first_all_floor95=first_floor95,
                           task_progress=progress, arms=dict(actions), all_hold=hold,
                           skills=dict(skills), failures=[dict(skill=k[0], reason=k[1], count=v)
                                                           for k, v in failures.items()],
                           effects=effects,
                           action_trace=[dict(step=t['segment'] + 1,
                               arms=[f"{c['robot_id']}:{c['arm']}:{c['target_id']}"
                                     for c in t['plan']['controls']])
                               for t in transitions]))
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('directories', nargs='+', type=Path)
    parser.add_argument('--full-trace', action='store_true')
    args = parser.parse_args()
    for directory in args.directories:
        result = summarize(directory)
        if not args.full_trace:
            for item in result:
                item.pop('action_trace')
        print(json.dumps(dict(directory=str(directory), episodes=result), ensure_ascii=False))


if __name__ == '__main__':
    main()
