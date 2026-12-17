"""B 组展示协议：真实账本身份、状态矩阵及只读展示边界。"""
from copy import deepcopy
import json

import pytest

from shinku.angelos.task_overview import project_overview
from shinku.angelos.task_presentation import project_task_error, project_task_presentation
from shinku.agent.task_state import AgentTaskStore, new_task
from shinku.agent_runtime import AgentScope
from shinku.agent_runtime.task_view import TaskViewReader


def sample():
    task = {'task_id': 'task-b', 'requester': 'owner', 'session': 'angelos:synthetic',
            'execution_attempt': 2, 'revision': 8, 'contract': None, 'tool_calls': []}
    view = {'schema_version': 1, 'available': True, 'task_id': 'task-b',
            'attempt': 2, 'version': 8, 'revision': 8, 'status': 'completed',
            'scope': {'requester': 'owner', 'session': 'angelos:synthetic'},
            'worker_active': False, 'cancel_requested': False,
            'execution': {'ledger_status': 'completed', 'coordinator_status': 'completed'},
            'verification': {'current_attempt': True, 'verified': False, 'accepted': True,
                             'satisfied': [], 'missing': [],
                             'layers': {'policy': 'agent_reply_delivery', 'reply_delivery': 'delivered'}},
            'delivery': {'status': 'not_recorded', 'sent': False, 'source': 'conversation_runtime'},
            'action_facts': {'resume_via_host_required': False, 'material_supplement_count': 0}}
    return task, view


@pytest.mark.parametrize('status', ['completed', 'failed', 'conflict'])
def test_existing_policy_name_alone_does_not_prove_reply_delivery(status):
    task, view = sample()
    view['status'] = status
    view['verification']['accepted'] = False
    # 提供一条回执使旧工作卡可见；策略名不能取代本轮肯定回执。
    data = project_overview(task, view, [{'status': 'ok'}])
    assert data['verification'] != 'reply_delivered'


@pytest.mark.parametrize('field,value', [('attempt', 1), ('version', 7), ('task_id', 'other')])
def test_existing_overview_rejects_mixed_snapshot(field, value):
    task, view = sample()
    view[field] = value
    data = project_overview(task, view, [{'status': 'ok'}])
    assert data['presentation']['available'] is False
    assert not data['files'] and not data['receiptChecks']


def actions(data):
    return {row['action']: row for row in data['allowed_actions']}


@pytest.mark.parametrize('status,worker,allowed', [
    ('queued', False, {'cancel'}), ('running', True, {'cancel'}),
    ('planning', True, {'cancel'}), ('yielded', False, {'cancel'}),
    ('waiting_background', True, {'cancel'}),
    ('waiting_user', False, {'cancel', 'supplement'}),
    ('blocked', False, {'cancel', 'resume', 'supplement'}),
    ('partial', False, {'cancel', 'resume', 'supplement'}),
    ('failed', False, {'resume', 'supplement'}), ('canceled', False, {'resume'}),
    ('completed', False, set()), ('unverified', False, set()),
    ('unknown', None, set()), ('conflict', False, set()), ('interrupted', False, set()),
])
def test_lifecycle_action_matrix_keeps_unknown_and_active_workers_closed(status, worker, allowed):
    _, view = sample()
    view.update(status=status, worker_active=worker)
    view['execution'].update(ledger_status=status, coordinator_status='blocked' if status == 'partial' else status)
    view['verification']['current_attempt'] = False
    data = project_task_presentation(view)
    assert {row['action'] for row in data['allowed_actions'] if row['allowed']} == allowed
    assert all(row['reason'] for row in data['allowed_actions'] if not row['allowed'])
    assert all(row['requires_revalidation'] is True for row in data['allowed_actions'])
    assert data['verification']['verified'] is False


@pytest.mark.parametrize('delivery,sent', [('failed', False), ('uncertain', False),
    ('dry_run', False), ('not_recorded', False), ('sent', True)])
@pytest.mark.parametrize('policy,verified,expected', [
    ('agent_reply_delivery', False, 'reply_only'), ('conversation_reply', False, 'reply_only'),
    ('ordinary_readonly_analysis', True, 'analysis_delivered'), ('', True, 'verified'),
])
def test_verification_never_infers_transport_or_business_success(policy, verified, expected, delivery, sent):
    _, view = sample()
    view['verification'].update(verified=verified, layers={'policy': policy, 'answer_evidence': 'unconfirmed'})
    view['delivery'].update(status=delivery, sent=sent)
    data = project_task_presentation(view)
    assert data['verification']['status'] == expected
    assert data['verification']['verified'] is verified
    assert data['delivery']['status'] == delivery and data['delivery']['sent'] is sent
    assert data['execution']['status'] == 'completed'


@pytest.mark.parametrize('status', ['partial', 'failed', 'blocked', 'waiting_user'])
def test_accepted_reply_can_describe_unfinished_work_without_claiming_verified_goal(status):
    _, view = sample()
    view['status'] = status
    data = project_task_presentation(view)
    assert data['verification']['status'] == 'reply_only'
    assert not data['verification']['verified'] and not data['delivery']['sent']
    assert data['execution']['status'] == status


def test_restored_attempt_ignores_old_acceptance_layers_and_check_names():
    _, view = sample()
    view.update(status='running', worker_active=True)
    view['verification'].update(current_attempt=False, verified=True, satisfied=['old-only'], missing=['old-gap'])
    data = project_task_presentation(view)
    assert data['verification']['status'] == 'pending'
    assert not data['verification']['policy'] and not data['verification']['accepted']
    assert not data['verification']['satisfied'] and not data['verification']['missing']
    assert 'old-only' not in json.dumps(data)


def test_verified_flag_with_missing_condition_cannot_promote_goal_success():
    _, view = sample()
    view['verification'].update(verified=True, missing=['required-check'], layers={})
    data = project_task_presentation(view)
    assert not data['verification']['verified'] and data['verification']['status'] == 'not_verified'


def test_cancel_request_never_claims_stopped_and_confirmed_stop_can_resume():
    _, view = sample()
    view.update(status='running', worker_active=True, cancel_requested=True)
    data = project_task_presentation(view)
    assert data['execution']['status'] == 'canceling'
    assert not any(r['allowed'] for r in data['allowed_actions'])
    view.update(status='canceled', worker_active=False)
    assert actions(project_task_presentation(view))['resume']['allowed']


def test_worker_exit_and_result_commit_both_gate_resume():
    _, view = sample()
    view.update(status='failed', worker_active=True)
    assert actions(project_task_presentation(view))['resume']['reason'] == 'task_already_active'
    view['worker_active'] = False
    view['execution']['finalization_pending'] = True
    assert not actions(project_task_presentation(view))['resume']['allowed']
    view['execution'].update(finalization_pending=False, coordinator_recovered_after_restart=True)
    data = project_task_presentation(view)
    assert data['execution']['recovered_after_restart'] and actions(data)['resume']['allowed']


@pytest.mark.parametrize('coordinator_status', ['queued', 'running'])
def test_queued_worker_is_still_busy_before_worker_thread_starts(coordinator_status):
    _, view = sample()
    view.update(status='blocked', worker_active=False)
    view['execution']['coordinator_status'] = coordinator_status
    data = actions(project_task_presentation(view))
    assert data['resume']['reason'] == data['supplement']['reason'] == 'task_already_active'


def test_recovered_terminal_worker_does_not_offer_a_cancel_it_will_reject():
    _, view = sample()
    view.update(status='blocked', worker_active=False)
    view['execution'].update(coordinator_status='failed', coordinator_recovered_after_restart=True)
    data = actions(project_task_presentation(view))
    assert data['cancel']['reason'] == 'task_already_failed' and data['resume']['allowed']


def interrupted_finalization_view():
    _, view = sample()
    view.update(status='failed', worker_active=False)
    view['execution'].update(ledger_status='running', coordinator_status='failed',
                             coordinator_recovered_after_restart=True, finalization_pending=True)
    return view


def test_confirmed_restart_exit_allows_resume_hint_but_keeps_ledger_and_other_action_rules():
    view = interrupted_finalization_view()
    before = deepcopy(view)
    data = project_task_presentation(view, question=None)
    hints = actions(data)
    assert hints['resume']['allowed'] and hints['resume']['requires_revalidation']
    assert hints['cancel']['reason'] == 'task_already_failed'
    assert hints['supplement']['reason'] == 'material_supplement_not_allowed'
    assert not any(hints[name]['allowed'] for name in ('answer', 'defer', 'undefer'))
    assert data['execution']['finalization_pending'] is True
    assert data['execution']['status'] == 'failed' and view == before


@pytest.mark.parametrize('location,key,value', [
    ('view', 'worker_active', True), ('view', 'worker_active', None),
    ('view', 'status', 'running'), ('view', 'status', 'queued'),
    ('view', 'status', 'unknown'), ('view', 'status', 'conflict'),
    ('execution', 'coordinator_recovered_after_restart', False),
    ('execution', 'coordinator_recovered_after_restart', None),
    ('execution', 'coordinator_status', 'running'), ('execution', 'coordinator_status', 'queued'),
    ('execution', 'coordinator_status', 'unknown'), ('execution', 'coordinator_status', 'completed'),
])
def test_pending_finalization_still_blocks_live_or_unconfirmed_exit(location, key, value):
    view = interrupted_finalization_view()
    target = view if location == 'view' else view['execution']
    target[key] = value
    hints = actions(project_task_presentation(view, question=None))
    assert not hints['resume']['allowed'] and not hints['supplement']['allowed']


def test_restart_hint_cannot_override_changed_version_or_host_denial():
    view = interrupted_finalization_view()
    stale = project_task_presentation(view, expected={'revision': view['revision'] - 1})
    assert not stale['available'] and not any(row['allowed'] for row in stale['allowed_actions'])
    denied = project_task_presentation(view, action_blocks={'resume': 'host_authorization_denied'})
    assert actions(denied)['resume']['reason'] == 'host_authorization_denied'


def test_question_defer_late_answer_and_absent_question_context_are_distinct():
    _, view = sample()
    view['status'] = 'waiting_user'
    question = {'id': 'q:' + 'a'*64, 'attempt': 2, 'version': 7}
    unread = actions(project_task_presentation(view))
    assert unread['resume']['reason'] == 'question_state_unavailable'
    assert actions(project_task_presentation(view, question=None))['resume']['allowed']
    current = actions(project_task_presentation(view, question=question))
    assert current['answer']['allowed'] and current['defer']['allowed']
    assert current['resume']['reason'] == 'question_answer_required'
    deferred = actions(project_task_presentation(view, question=question, deferred_question=True))
    assert deferred['undefer']['allowed'] and not deferred['answer']['allowed']
    question['attempt'] = 1
    old = actions(project_task_presentation(view, question=question))
    assert not old['answer']['allowed'] and old['resume']['reason'] == 'question_not_current'


def test_context_denials_only_restrict_and_external_owner_cannot_resume_here():
    _, view = sample()
    view['status'] = 'blocked'
    before = project_task_presentation(view)
    denied = project_task_presentation(view, action_blocks={'resume': 'task_workspace_changed',
                                                          'supplement': 'host_authorization_denied'})
    assert actions(before)['resume']['allowed']
    assert actions(denied)['resume']['reason'] == 'task_workspace_changed'
    assert actions(denied)['supplement']['reason'] == 'host_authorization_denied'
    view['action_facts']['resume_via_host_required'] = True
    assert actions(project_task_presentation(view))['resume']['reason'] == 'resume_via_host_required'
    view['action_facts']['material_supplement_count'] = 16
    assert not actions(project_task_presentation(view))['supplement']['allowed']


@pytest.mark.parametrize('patch', [
    {'schema_version': 2}, {'schema_version': True}, {'attempt': True}, {'attempt': 0},
    {'task_id': ''}, {'revision': 7}, {'version': True}, {'available': False},
])
def test_incomplete_or_inconsistent_identity_never_falls_back_to_success(patch):
    _, view = sample()
    view.update(patch)
    data = project_task_presentation(view)
    assert not data['available'] and data['task_id'] is None
    assert not data['verification']['verified'] and not data['delivery']['sent']
    assert not any(row['allowed'] for row in data['allowed_actions'])


@pytest.mark.parametrize('expected', [{'task_id': 'foreign'}, {'attempt': 1}, {'revision': 9},
    {'scope': {'requester': 'foreign', 'session': 'angelos:synthetic'}}])
def test_explicit_binding_rejects_cross_task_attempt_revision_and_scope(expected):
    _, view = sample()
    assert not project_task_presentation(view, expected=expected)['available']


def test_legacy_version_alias_and_pure_projection_do_not_write_or_cache():
    _, view = sample()
    view.pop('revision')
    original = deepcopy(view)
    one, two = project_task_presentation(view), project_task_presentation(view)
    assert one == two and view == original
    assert one['revision'] == one['version'] == 8
    one['verification']['satisfied'].append('local mutation')
    assert project_task_presentation(view) == two


def test_unknown_state_and_inconsistent_sent_flag_are_not_success():
    _, view = sample()
    view.update(status={'unrecognized': 'state'})
    view['delivery'].update(status='sent', sent=False)
    data = project_task_presentation(view)
    assert data['status'] == 'unknown' and data['verification']['status'] == 'unknown'
    assert data['delivery']['status'] == 'uncertain' and not data['delivery']['sent']


@pytest.mark.parametrize('code,category', [('question_answer_required', 'input'),
    ('task_version_conflict', 'conflict'), ('host_authorization_denied', 'permission'),
    ('task_store_unavailable', 'unavailable'),
    ('planner_error:context_summary_failed', 'planner'),
    ('conversation_call_failed', 'execution')])
def test_error_protocol_keeps_machine_codes_without_exposing_exception_text(code, category):
    result = project_task_error(code)
    assert result['code'] == code and result['category'] == category
    unsafe = project_task_error('api_key=synthetic-secret /tmp/private.txt', diagnostic_id='unsafe text')
    assert unsafe['code'] == 'task_state_unavailable' and not unsafe['diagnostic_id']
    assert 'synthetic-secret' not in str(unsafe) and '/tmp/' not in str(unsafe)


def test_reader_revision_facts_and_redacted_diagnostic_are_traceable(caplog, monkeypatch):
    store = AgentTaskStore(clock=lambda: 1000)
    scope = AgentScope('owner', 'angelos:synthetic')
    row = new_task(task_id='task-b', requester=scope.requester, session=scope.session,
                   request='合成请求', message_id='source-b', contract=None)
    row.update(execution_attempt=1, status='blocked', material_supplements=[])
    store.save(row)
    try:
        reader = TaskViewReader(store)
        view = reader.get(scope, 'task-b')
        assert view['version'] == view['revision']
        assert view['action_facts'] == {'resume_via_host_required': False, 'material_supplement_count': 0}
        def broken(*args, **kwargs):
            raise OSError('api_key=synthetic-secret /tmp/private.txt')
        monkeypatch.setattr(store, 'get', broken)
        data = project_task_presentation(reader.get(scope, 'task-b'))
        diagnostic_id = data['error']['diagnostic_id']
        assert len(diagnostic_id) == 32 and diagnostic_id in caplog.text
        assert 'OSError' in caplog.text
        assert 'synthetic-secret' not in str(data) + caplog.text
    finally:
        store.close()


def test_delivery_observer_failure_stays_separate_and_has_traceable_diagnostic(caplog):
    store = AgentTaskStore(clock=lambda: 1000)
    scope = AgentScope('owner', 'angelos:synthetic')
    row = new_task(task_id='task-b', requester=scope.requester, session=scope.session,
                   request='合成请求', message_id='source-b', contract=None)
    row.update(execution_attempt=1, status='completed', completion_attempt=1,
               completion={'accepted': True, 'status': 'completed', 'missing': []})
    store.save(row)
    def broken(_scope):
        raise OSError('api_key=synthetic-secret')
    try:
        data = project_task_presentation(TaskViewReader(store, delivery_reader=broken).get(scope, 'task-b'))
        assert data['verification']['verified'] and data['execution']['status'] == 'completed'
        assert data['delivery']['status'] == 'unknown' and not data['delivery']['sent']
        diagnostic = data['delivery']['error']['diagnostic_id']
        assert len(diagnostic) == 32 and diagnostic in caplog.text
        assert 'synthetic-secret' not in str(data) + caplog.text
    finally:
        store.close()
