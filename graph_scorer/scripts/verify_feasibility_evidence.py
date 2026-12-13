"""Original DEVELOPMENT tasks only: verify evidence alignment, not success rate."""
import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np

from c3_dreamerv3_habitat_env import make_env


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--specs', nargs='+', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--steps', type=int, default=24)
    args = parser.parse_args()
    if args.steps < 1 or args.output.exists():
        raise ValueError('positive budget and new output required')
    args.output.mkdir(parents=True)
    report = dict(scope='original training-pool evidence integration, not performance', tasks={})
    for path in args.specs:
        spec = json.loads(path.read_text())
        if spec.get('task_origin') != 'original_benchmark_training_pool':
            raise ValueError('original development task spec required')
        root = args.output / path.stem
        kwargs = dict(spec['kwargs'], output=str(root), candidate_abi='semantic_v2',
                      gpu_device_id=1, seed=20261203)
        env = make_env(**kwargs)
        dispatches = []
        try:
            obs = env.reset()
            for step in range(args.steps):
                assert 'precondition_label' not in obs and 'feasibility_label' not in obs
                batch = env.encoder.last_semantic_batch
                count = len(env.decision.plan_menu)
                assert np.all(batch.labels['precondition_label'][:count] == 1)
                assert np.all(batch.labels['precondition_label'][count:] == -2)
                assert np.all(batch.labels['feasibility_label'][:count] == -1)
                slot = env.provider.observed_teacher_plan(seed=20261203, step=step)
                plan = env.decision.plan_menu[slot]
                dispatches.append((env.boundary.identity, plan.plan_id))
                obs = env.step(dict(reset=False, plan=np.int32(slot)))
                evidence = env.provider.last_execution_evidence
                assert (evidence['observation_sha256'], evidence['plan_id']) == dispatches[-1]
                assert evidence['feasibility_label'] == -1
                if obs['is_last']:
                    break
            rows = [json.loads(line) for line in
                    (env.writer.directory / 'candidate_evidence.jsonl').read_text().splitlines()]
            admissions = [row for row in rows if row['stage'] == 'admission']
            executions = [row for row in rows if row['stage'] == 'execution']
            assert len(executions) == len(dispatches)
            assert [(row['observation_sha256'], row['plan_id']) for row in executions] == dispatches
            for row in admissions:
                passed = all(c['passed'] for c in row['checks'])
                assert row['admitted'] == passed
                assert row['precondition_label'] == int(passed)
                assert row['feasibility_label'] == (-1 if passed else 0)
            task = dict(segments=len(dispatches),
                admission_rows=len(admissions), rejected=sum(not r['admitted'] for r in admissions),
                execution_outcomes=dict(Counter(str(r['outcome_label']) for r in executions)),
                failure_reasons=dict(Counter(robot['receipt'].get('failure_reason', '')
                    for row in executions for robot in row['robots']
                    if robot['receipt'].get('failure_reason'))),
                gate_checks=dict(Counter(c['rule'] for r in admissions for c in r['checks'])),
                stopped_at_budget=not bool(obs['is_last']),
                task_completed=sorted(env.provider.task_order.completed_task_ids))
            report['tasks'][path.stem] = task
            print(json.dumps(dict(task=path.stem, **task)), flush=True)
            (args.output / 'report.json').write_text(json.dumps(report, indent=2) + '\n')
        finally:
            env.close()


if __name__ == '__main__':
    main()
