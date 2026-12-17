"""冻结旧 Service 的真实等待记录夹具；无 mode，不用删除新任务字段伪造历史。

来源：6bafa1d6d053a28a3355eb416cad0851aa2c9095 的 turn_env，确定性一次 wait。
仅把临时工作区改成占位符；载入时刷新时间和相应结果 hash。历史调用计数
来自该记录的实际 budget.requests，不计为新版 Service 的模型调用。
"""
from copy import deepcopy
import json

from shinku.agent_runtime import TaskHandle
from shinku.agent_runtime.contracts import canonical_hash
from shinku.tasks.coordinator import AgentTaskRecord


LEGACY_WAITING = r'''{
  "task_id": "agent:3d4380d3924335bedb2187b6dd932945",
  "requester": "owner",
  "session": "angelos:one",
  "requests": [
    {
      "message_id": "resume",
      "text": "说明工作方案"
    }
  ],
  "contract": {
    "goal": "Create and verify an isolated demo file",
    "deliverables": [
      "${WORKSPACE}/agent-demo.txt"
    ],
    "scope": [
      "${WORKSPACE}"
    ],
    "requirements": [
      {
        "id": "file",
        "description": "Verified demo file",
        "effect": "write",
        "targets": [
          "${WORKSPACE}/agent-demo.txt"
        ],
        "checks": {
          "contains": "standalone agent verified"
        }
      }
    ]
  },
  "status": "waiting_user",
  "tool_calls": [],
  "evidence": [],
  "failed_attempts": [],
  "notes": {
    "hypotheses": [],
    "ruled_out": [],
    "remaining": [],
    "blocker": ""
  },
  "completion": {},
  "last_report": "",
  "inflight": [],
  "uncertain_attempts": [],
  "request_digest": "79cd2b4e998b9d825fd92f21e06557fccf4658b842584db8b20eb8d85b85c550",
  "confirmed_constraints": [],
  "source_data": [],
  "execution_attempt": 1,
  "execution_owner": "agent_service",
  "input_mode": "conversation",
  "host_grant": {
    "reference": "offline-demo",
    "allowed_tools": [
      "demo_file",
      "read_task_records"
    ],
    "permission_mode": "ask",
    "policy": {
      "allowed": [],
      "blocked": [],
      "risk_by_tool": {
        "read_task_records": "low",
        "demo_file": "low"
      },
      "default_risk": "medium",
      "approval_required_by_risk": [
        "high",
        "medium"
      ]
    }
  },
  "budget": {
    "max_requests": 12,
    "max_tokens": 600000,
    "max_tools": 8,
    "max_active_seconds": 30,
    "requests": 1,
    "tokens": 72332,
    "tools": 0,
    "reported_tokens": 0,
    "estimated_requests": 1,
    "reason": "",
    "active_seconds": 0.02308668300975114,
    "limit_mode": "bounded",
    "token_accounting": "reported_usage_or_conservative_reservation",
    "profile": "independent-agent",
    "managed": true,
    "stage": "working",
    "last_reservation": 72332,
    "rejected_reservation": 0
  },
  "updated": 1793718135.8234177,
  "revision": 5,
  "analysis_plan_origin": {
    "request_binding": "b389ddf8f8ffc2f31f5bd6d6c8125ee66e38bc69f34d727d57a66724b78496de",
    "requirements": {}
  },
  "contract_history": [
    null
  ],
  "completion_attempt": 1,
  "progress": {
    "failure_attempts": {},
    "budget_stage": "working",
    "answer_drafts": [
      {
        "text": "等补充信息。",
        "sha256": "d691f1ac1ee858fc2f93a929e18fad3bd595cf8a5221308f0a1b477a9618f8c0",
        "request_binding": "b389ddf8f8ffc2f31f5bd6d6c8125ee66e38bc69f34d727d57a66724b78496de",
        "attempt": 1,
        "scope": {
          "task_id": "agent:3d4380d3924335bedb2187b6dd932945",
          "requester": "owner",
          "session": "angelos:one"
        },
        "message_kind": "wait",
        "outcome": "",
        "source": "execution_model",
        "is_fact_evidence": false,
        "validated": false
      }
    ]
  },
  "stop_reason": "",
  "execution_result_version": 5,
  "execution_result": {
    "schema_version": 1,
    "task_id": "agent:3d4380d3924335bedb2187b6dd932945",
    "attempt": 1,
    "version": 5,
    "updated": 1793718135.8234177,
    "scope": {
      "requester": "owner",
      "session": "angelos:one"
    },
    "original_requests": [
      {
        "message_id": "resume",
        "text": "说明工作方案"
      }
    ],
    "constraints": [],
    "contract": {
      "goal": "Create and verify an isolated demo file",
      "deliverables": [
        "${WORKSPACE}/agent-demo.txt"
      ],
      "scope": [
        "${WORKSPACE}"
      ],
      "requirements": [
        {
          "id": "file",
          "description": "Verified demo file",
          "effect": "write",
          "targets": [
            "${WORKSPACE}/agent-demo.txt"
          ],
          "checks": {
            "contains": "standalone agent verified"
          }
        }
      ]
    },
    "execution": {
      "status": "waiting_user",
      "reason": "",
      "source": "agent_executor",
      "result_available": true
    },
    "verification": {
      "source": "completion_verifier"
    },
    "evidence": [],
    "facts": [],
    "artifacts": [],
    "remaining": [
      "file"
    ],
    "uncertainties": [],
    "budget": {
      "max_requests": 12,
      "max_tokens": 600000,
      "max_tools": 8,
      "max_active_seconds": 30,
      "requests": 1,
      "tokens": 72332,
      "tools": 0,
      "reported_tokens": 0,
      "estimated_requests": 1,
      "reason": "",
      "active_seconds": 0.02308668300975114,
      "limit_mode": "bounded",
      "token_accounting": "reported_usage_or_conservative_reservation",
      "profile": "independent-agent",
      "managed": true,
      "stage": "working",
      "last_reservation": 72332,
      "rejected_reservation": 0
    },
    "execution_report": {
      "text": "等补充信息。",
      "source": "execution_model",
      "is_fact_evidence": false
    },
    "delivery": {
      "status": "not_recorded",
      "sent": false,
      "source": "delivery_not_attached"
    },
    "information": {
      "schema_version": 1,
      "status": "unknown",
      "required_status": "unknown",
      "reason": "legacy_source_completeness_unknown",
      "upstream_completeness": "unknown",
      "export_gaps": [],
      "projection": {
        "schema_version": 1,
        "status": "complete",
        "source_representation": "provided_value",
        "upstream_completeness": "unknown",
        "gaps": [],
        "gap_count": 0,
        "omitted_gap_records": 0
      }
    },
    "presentation": {
      "schema_version": 1,
      "optional_success_receipts": false,
      "policy_source": "host_export",
      "detail_policy_version": 2,
      "material_recovery": false,
      "required": "goals_constraints_facts_conditions_artifacts_limits"
    },
    "result_hash": "baca499c4a1e47a891399f5b1bb7a9ab45f3738c9e298585ebe36da59e713edd"
  }
}'''


def legacy_waiting_record(root):
    raw = LEGACY_WAITING.replace('${WORKSPACE}', json.dumps(str(root), ensure_ascii=False)[1:-1])
    return json.loads(raw)


def install_legacy_task(service, task):
    """只用于隔离测试：原样导入旧版已保存记录，不经过新版 submit/save。"""
    task = deepcopy(task)
    task['updated'] = service.task_store.clock()
    if task.get('execution_result'):
        result = task['execution_result']
        result['updated'] = task['updated']
        result['result_hash'] = canonical_hash({k: v for k, v in result.items() if k != 'result_hash'})
    assert 'execution_mode' not in task
    with service.task_store._transaction() as db:
        assert db.execute('SELECT 1 FROM agent_conversation_tasks WHERE task_id=?', (task['task_id'],)).fetchone() is None
        db.execute('INSERT INTO agent_conversation_tasks VALUES (?, ?, ?, ?, ?)',
            (task['task_id'], task['requester'], task['session'], task['updated'], json.dumps(task, ensure_ascii=False)))
    # 冻结旧运行也有 attempt=1 的协调器原件；只导入业务账会制造假冲突。
    # 这里重建旧版无 handler 的等待记录，不派发任务或重放首轮模型调用。
    now = service.coordinator.clock()
    record = AgentTaskRecord(task['task_id'], goal=task['requests'][0]['text'],
        profile_user_id=task['requester'], session_id=task['session'], status='waiting_user',
        attempt=task['execution_attempt'], created_at=now, updated_at=now, started_at=now, finished_at=now,
        metadata={'agent_task_id': task['task_id'], 'retry_policy': 'fresh_continuation_only',
            'rounds': 1, 'tool_calls': 0, 'last_stage': 'waiting_user',
            'budget': deepcopy(task['budget']), 'agent_status': 'waiting_user'})
    with service.coordinator._lock:
        assert task['task_id'] not in service.coordinator._records
        service.coordinator._records[task['task_id']] = record
        service.coordinator._persist_record(record)
    return TaskHandle(task['task_id'], task['execution_attempt'], task['revision'])


def legacy_waiting_fixture(service, tool, calls):
    """原 legacy 用例的首轮改为导入真实旧记录；后两次由新执行器真实调用。"""
    task = legacy_waiting_record(tool.path.parent)
    handle = install_legacy_task(service, task)
    assert task['budget']['requests'] == 1 and not calls
    # 保留原用例累计三次的断言，并明确第一项是旧运行的已记录调用。
    calls.append({'historical_fixture': '6bafa1d', 'response': {'kind': 'wait',
        'text': '等补充信息。', 'task_contract': deepcopy(task['contract'])}})
    return handle
