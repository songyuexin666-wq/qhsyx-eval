"""Pipeline Habitat collection with learner callbacks over existing workers.

Habitat already runs in a separate interpreter per WorkerEnv. There is no need
to fork another JAX/portal process around it.  The next environment segment is
dispatched before replay/learner callbacks process the current transition, so
renderer GPUs and the learner GPU work concurrently.  Upstream transition
alignment, episode masks and replay worker identities remain unchanged.
"""
import embodied
import elements
import numpy as np


class ParallelHabitatDriver(embodied.Driver):
    def __init__(self, workers):
        # Initialize upstream spaces, callbacks and reset without new processes.
        super().__init__([lambda worker=worker: worker for worker in workers],
                         parallel=False)
        self.pipes = workers
        self.parallel = True
        self._pending = False

    def _receive(self, worker):
        return worker.receive()

    def _send(self):
        acts = self.acts
        assert all(len(value) == self.length for value in acts.values())
        assert all(isinstance(value, np.ndarray) for value in acts.values())
        rows = [{key:value[index] for key,value in acts.items()}
                for index in range(self.length)]
        for worker,row in zip(self.pipes,rows):
            worker.send(('step',row))
        self._pending = True

    def __call__(self, policy, steps=0, episodes=0):
        """Run upstream transition semantics with one in-flight Habitat step."""
        step = episode = 0
        while step < steps or episode < episodes:
            if not self._pending:
                self._send()
            observations = [self._receive(worker) for worker in self.pipes]
            self._pending = False
            obs = {key:np.stack([row[key] for row in observations])
                   for key in observations[0]}
            logs = {key:value for key,value in obs.items()
                    if key.startswith('log/')}
            obs = {key:value for key,value in obs.items()
                   if not key.startswith('log/')}
            assert all(len(value) == self.length for value in obs.values()), obs
            self.carry, acts, outs = policy(self.carry,obs,**self.kwargs)
            assert all(key not in acts for key in outs), (
                list(outs),list(acts))
            if obs['is_last'].any():
                mask = ~obs['is_last']
                acts = {key:self._mask(value,mask) for key,value in acts.items()}
            self.acts = {**acts,'reset':obs['is_last'].copy()}
            trans = {**obs,**acts,**outs,**logs}
            next_step = step + len(obs['is_first'])
            next_episode = episode + int(obs['is_last'].sum())
            # Dispatch before learner callbacks. The chosen action and policy
            # carry were computed from this exact observation, so this only
            # adds one environment step of policy lag relative to the ensuing
            # parameter update; it does not shift action/transition alignment.
            if next_step < steps or next_episode < episodes:
                self._send()
            for index in range(self.length):
                transition = elements.tree.map(lambda value:value[index],trans)
                for callback in self.callbacks:
                    callback(transition,index,**self.kwargs)
            step,episode = next_step,next_episode

    def close(self):
        # A learner exception can leave the prefetched step in flight. Drain it
        # before asking workers to close so a large observation cannot fill the
        # pipe and force an otherwise healthy Habitat process to be killed.
        if self._pending:
            for worker in self.pipes:
                try:
                    self._receive(worker)
                except BaseException:
                    pass
            self._pending = False
        for worker in self.envs:
            worker.close()
