from types import SimpleNamespace as NS

import pytest

from graph_scorer.c3.task_ir.order import TaskOrderTracker


def _tracker(edges=(('call', 'select'), ('select', 'inspect'))):
    mission = NS(subtasks=(
        NS(task_id='cover', task_type='coverage'),
        NS(task_id='call', task_type='manipulate'),
        NS(task_id='select', task_type='manipulate'),
        NS(task_id='inspect', task_type='semantic_search')),
        precedence=edges)
    requirement = NS(semantic_queries=(
        NS(query_id='q-call', source_task_id='call'),
        NS(query_id='q-select', source_task_id='select'),
        NS(query_id='q-inspect', source_task_id='inspect')))
    return TaskOrderTracker(mission, requirement)


def test_task_order_requires_actual_predecessor_completion():
    tracker = _tracker()
    assert not tracker.ready('select')
    status = {'q-call': 'DONE', 'q-select': 'ACTIVE', 'q-inspect': 'ACTIVE'}
    tracker.admit_query('q-call', status)
    assert tracker.ready('select')
    assert not tracker.ready('inspect')
    status['q-select'] = 'DONE'
    tracker.admit_query('q-select', status)
    status['q-inspect'] = 'DONE'
    tracker.admit_query('q-inspect', status)
    assert tracker.order_valid()
    assert tracker.completed_at['call'] < tracker.completed_at['select']
    assert tracker.completed_at['select'] < tracker.completed_at['inspect']


def test_out_of_order_completion_cannot_be_accepted_later():
    tracker = _tracker()
    status = {'q-call': 'ACTIVE', 'q-select': 'DONE', 'q-inspect': 'ACTIVE'}
    tracker.admit_query('q-select', status)
    assert 'select' in tracker.rejected
    status['q-call'] = 'DONE'
    tracker.admit_query('q-call', status)
    tracker.admit_query('q-select', status)
    assert not tracker.order_valid()
    assert 'select' not in tracker.completed_task_ids


def test_early_coverage_does_not_become_valid_retroactively():
    tracker = _tracker(edges=(('call', 'cover'),))
    tracker.admit_coverage('cover')
    tracker.admit_query('q-call', {'q-call': 'DONE'})
    tracker.admit_coverage('cover')
    assert not tracker.order_valid()
    assert 'cover' not in tracker.completed_task_ids


def test_cyclic_or_uncompletable_precedence_is_rejected():
    with pytest.raises(ValueError, match='cycle'):
        _tracker(edges=(('call', 'select'), ('select', 'call')))
    with pytest.raises(ValueError, match='no completion predicate'):
        mission = NS(subtasks=(
            NS(task_id='relay', task_type='comm_relay'),
            NS(task_id='call', task_type='manipulate')),
            precedence=(('relay', 'call'),))
        TaskOrderTracker(mission, NS(semantic_queries=(
            NS(query_id='q-call', source_task_id='call'),)))
