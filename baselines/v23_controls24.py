"""Evaluate accepted 10k PPO+BC and BlackBox controls on Dev24, yielding to LIFT."""
import fcntl
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
import traceback

from c3_evaluation_contract import file_sha256, verify_checkpoint
from dev24_tasks import HOME, ROOT, load
from v23_binding import source_run, verify_core
from v23_follow import BASE, REPO, reserve
from v23_protocol import SEED, TEACHER, check_agent, cut, read
from v23_report import validate
from v23_stage1 import write

ARMS = ('ppo', 'blackbox')
RUN = ROOT.parent
FOLDER = RUN / 'schedule'
LEGACY = REPO / 'baselines/legacy/train_c3_ppo_baseline.py'


def confirm(ok, message):
    if not ok:
        raise ValueError(message)


def pin(arm):
    verify_core()
    train = source_run(RUN, arm)
    path = RUN / arm / 'dev/10000'
    marker = read(path / 'accepted.json')
    report = path / 'evaluation/report.json'
    data = read(report)
    validate(data, arm, 10000)
    digest = marker['checkpoint']
    confirm(file_sha256(report) == marker['report'] and data['checkpoint_agent_sha256'] == digest,
            'unverified 10k Dev10 report')
    if arm == 'ppo':
        path = train / 'ckpt/baseline_00010000.pkl'
        confirm(file_sha256(path) == digest and file_sha256(LEGACY) == data['policy_impl_sha256'],
                'PPO weights or implementation changed')
        return dict(agent_sha256=digest, path=str(path))
    record = read(path / 'evaluation/checkpoint_snapshot/record.json')
    verify_checkpoint(record)
    check_agent(read(train / 'integration.json')['nsr_evaluation_binding']['agent'], arm)
    confirm(record['id'] == cut(train, 10000) and record['source_run'] == str(train)
            and record['agent_sha256'] == digest, 'wrong H3 control snapshot')
    return record


class PPO:
    """Use the same CPU features, mask and argmax as the accepted PPO Dev10 evaluator."""
    def __init__(self, record):
        import numpy as np
        from legacy import train_c3_ppo_baseline as model
        self.model = model
        self.record = record
        self.verify()
        _, ckpt = model.load_checkpoint(Path(record['path']))
        self.verify()
        meta = ckpt['meta']
        confirm(ckpt['step'] == 10000 and meta['algorithm'] == 'ppo_bc_same_teacher'
                and meta['seed'] == SEED and meta['teacher_sha256'] == TEACHER
                and meta['reward_v4_clean'] and meta['bc_scale'] == .4
                and model.jax.default_backend() == 'cpu', 'incompatible PPO training')
        self.params, self.meta = ckpt['params'], meta
        self.rng = np.random.default_rng(meta['seed'] + 99991)

    def verify(self):
        confirm(file_sha256(Path(self.record['path'])) == self.record['agent_sha256'],
                'PPO checkpoint changed')

    def choose(self, obs):
        import numpy as np
        m = self.model
        x, valid = m.plan_features(obs, self.meta['plans'], self.meta['width'])
        probs, _ = m.policy_forward(self.params, m.jnp.asarray(x[None]), m.jnp.asarray(valid[None]))
        probs = np.asarray(probs)[0]
        confirm(np.isfinite(probs).all() and valid.any(), 'invalid PPO distribution')
        slot = m.choose_action(probs, valid, self.rng, greedy=True)
        confirm(valid[slot], 'illegal PPO action')
        return slot


def reference():
    graph = RUN.with_name(RUN.name + '_graph_front') / 'dev24/graph'
    weight = pin('graph')['agent_sha256']
    manifest = load()
    confirm(len(manifest['tasks']) == 24 and manifest['budget'] == 10000
            and read(graph / 'summary.json')['agent'] == weight, 'wrong Graph reference')
    refs = {}
    for i, task in enumerate(manifest['tasks']):
        row = read(graph / task['name'] / 'result.json')
        confirm(row['arm'] == 'graph' and row['task'] == task['name'] and row['checkpoint'] == weight
                and row['seed'] == manifest['nav'][i]['seed'] and row['family'] == task['family']
                and row['route_reward'] == 0 and len(row['reset_sha256']) == 64, 'invalid Graph row')
        refs[task['name']] = row
    return refs


def priority():
    # Yield before the primary queue's 2k and 5k cuts. Never preempt a live episode.
    if shutil.disk_usage(RUN).free < 140 * 2**30:
        return 'disk'
    status = RUN / 'lift/train/checkpoint_status.json'
    if status.exists():
        step = read(status)['step']
        for budget in (2000, 5000):
            if step >= budget and not (RUN / f'lift/dev/{budget}/accepted.json').exists():
                phase = read(RUN.with_name(RUN.name + '_graph_front')/'schedule/parallel.json')['task']
                if phase in (f'waiting_cut_{budget}', f'running_cut_{budget}'):
                    return f'lift_{budget}'
    return None


def validate_row(row, ref, arm, weight):
    confirm(row['arm'] == arm and row['checkpoint'] == weight and row['route_reward'] == 0
            and 1 <= row['steps'] <= 64 and all(row[k] == ref[k] for k in
            ('task', 'family', 'seed', 'spawn', 'reset_sha256', 'discount_gamma')),
            'different Dev24 episode or checkpoint')


def worker(arm):
    from dev24_eval import agent_for, episode, start, summarize
    manifest = load()
    refs, record = reference(), pin(arm)
    dest = ROOT / arm
    dest.mkdir(exist_ok=True, parents=True)
    policy = PPO(record) if arm == 'ppo' else None
    rows = []
    for i, task in enumerate(manifest['tasks']):
        ref = refs[task['name']]
        out = dest / task['name']
        if not (out / 'result.json').exists():
            if priority():
                return 75
            out.mkdir()
            env, obs, ns = start(task, out)
            try:
                if policy is None:
                    policy = agent_for(env, arm, record, dest, 'cuda')
                episode(env, obs, ns, policy, task, arm, record, out, i, reference=ref)
            finally:
                env.close()
        row = read(out / 'result.json')
        validate_row(row, ref, arm, record['agent_sha256'])
        rows.append(row)
    confirm(pin(arm) == record, 'changed checkpoint')
    if not (dest / 'summary.json').exists():
        summarize(manifest, record, dest, rows)
    summary = read(dest / 'summary.json')
    confirm(summary['agent'] == record['agent_sha256'] and summary['groups']['all']['n'] == 24
            and summary['groups']['all']['completed'] == sum(r['success'] for r in rows),
            'incomplete Dev24 report')
    return 0


def queue():
    done, failures = [], []

    def state(task):
        write(FOLDER/'controls24.json', dict(task=task, time=time.strftime('%F %T'),
              pid=os.getpid(), completed=done, failures=failures, gpu=0))
        print(time.strftime('%F %T'), task, flush=True)

    with (FOLDER/'controls24.lock').open('a') as queue_lock:
        fcntl.flock(queue_lock, fcntl.LOCK_NB | fcntl.LOCK_EX)
        for arm in ARMS:
            try:
                while True:
                    wait = priority()
                    if wait:
                        state('waiting_' + wait)
                        time.sleep(60)
                        continue
                    with (HOME/'yuexin/.v22-gpu-0.lock').open('a') as lock:
                        try:
                            reserve(RUN, 0, lock)
                        except (BlockingIOError, subprocess.TimeoutExpired, RuntimeError):
                            state('waiting_gpu0')
                        else:
                            state('running_' + arm)
                            env = dict(os.environ, CUDA_VISIBLE_DEVICES='0', DEV24_LOCK_FD=str(lock.fileno()),
                                       JAX_PLATFORMS='cpu' if arm == 'ppo' else 'cuda',
                                       XLA_PYTHON_CLIENT_PREALLOCATE='false',
                                       XLA_PYTHON_CLIENT_MEM_FRACTION='0.45')
                            with (FOLDER/f'dev24-{arm}.log').open('a') as log:
                                code = subprocess.call([sys.executable, '-u', __file__, arm],
                                    stdout=log, stderr=subprocess.STDOUT, env=env,
                                    pass_fds=(lock.fileno(),))
                            if code == 0:
                                done.append(arm)
                                break
                            if code != 75:
                                raise RuntimeError(f'{arm} failed, see dev24-{arm}.log')
                    time.sleep(60)
            except Exception:
                failures.append(arm)
                traceback.print_exc()
        state('review_failures' if failures else 'complete')
        return int(bool(failures))


if __name__ == '__main__':
    os.umask(0o077)
    os.chdir(REPO)
    confirm(RUN.parent == BASE and RUN.name.startswith('v23_retrain_')
            and (RUN/'lift/git_head').read_text().strip() == subprocess.check_output(
                ['git','rev-parse','HEAD'], text=True).strip(), 'unexpected Dev run')
    mode = sys.argv[1]
    if mode == 'check':
        print('Verified Graph resets:', len(reference()))
        for name in ARMS:
            record = pin(name)
            if name == 'ppo':
                PPO(record)
            print('Verified 10k:', name, record['agent_sha256'][:12])
    elif mode == 'queue':
        sys.exit(queue())
    else:
        confirm(mode in ARMS and os.environ.get('CUDA_VISIBLE_DEVICES') == '0'
                and os.path.samefile('/proc/self/fd/' + os.environ['DEV24_LOCK_FD'],
                                     HOME/'yuexin/.v22-gpu-0.lock'), 'use queue')
        sys.exit(worker(mode))
