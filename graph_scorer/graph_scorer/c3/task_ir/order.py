"""Episode-local evidence that TaskIR predecessors finished before successors."""

from collections import defaultdict


class TaskOrderTracker:
    def __init__(self, mission, requirement):
        self.task_types = {task.task_id: task.task_type for task in mission.subtasks}
        self.query_to_task = {query.query_id: query.source_task_id
                              for query in requirement.semantic_queries}
        self.queries_by_task = defaultdict(set)
        for query_id, task_id in self.query_to_task.items():
            self.queries_by_task[task_id].add(query_id)
        self.predecessors = defaultdict(set)
        self.edges = tuple(mission.precedence)
        for source, target in self.edges:
            if source not in self.task_types or target not in self.task_types:
                raise ValueError('TaskIR precedence references an unknown task')
            if (self.task_types[source] != 'coverage'
                    and source not in self.queries_by_task):
                raise ValueError('TaskIR precedence source has no completion predicate')
            self.predecessors[target].add(source)
        # A cycle cannot admit its first task, so reject it at reset instead of
        # letting an episode appear to be an exploration dead end.
        visiting, visited = set(), set()

        def visit(task_id):
            if task_id in visiting:
                raise ValueError('TaskIR precedence contains a cycle')
            if task_id in visited:
                return
            visiting.add(task_id)
            for source in self.predecessors[task_id]:
                visit(source)
            visiting.remove(task_id)
            visited.add(task_id)

        for task_id in self.task_types:
            visit(task_id)
        self.completed_at = {}
        self.rejected = set()
        self.sequence = 0

    @property
    def completed_task_ids(self):
        return frozenset(self.completed_at)

    def ready(self, task_id):
        return all(source in self.completed_at
                   for source in self.predecessors[task_id])

    def _complete(self, task_id):
        if task_id in self.completed_at or task_id in self.rejected:
            return False
        if not self.ready(task_id):
            # Coverage can reach its threshold before a predecessor without
            # any policy action. Do not retroactively award it after the fact.
            self.rejected.add(task_id)
            return False
        self.sequence += 1
        self.completed_at[task_id] = self.sequence
        return True

    def admit_query(self, query_id, query_status):
        task_id = self.query_to_task[query_id]
        if all(query_status.get(other) == 'DONE'
               for other in self.queries_by_task[task_id]):
            self._complete(task_id)

    def admit_coverage(self, task_id):
        if self.task_types[task_id] != 'coverage':
            raise ValueError('only coverage tasks use coverage completion')
        self._complete(task_id)

    def order_valid(self):
        return not self.rejected and all(
                   source in self.completed_at and target in self.completed_at
                   and self.completed_at[source] < self.completed_at[target]
                   for source, target in self.edges)
