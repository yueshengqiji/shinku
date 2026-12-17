"""真实离线 Agent 生成/核验回执 → 显式历史归档，核对原账本及执行次数不变。

这里的 resolver 是集成样例：当前宿主资格与原结果归属同时成立才交给归档库。
测试不接线 Workbench/API，不代表正式宿主已加载归档能力。
"""
from dataclasses import replace
from pathlib import Path

import pytest

from shinku.agent_runtime.contracts import AgentBoundaryError, AgentScope
from shinku.agent_runtime.demo import demo_request, demo_service
from shinku.angelos.artifact_store import ArtifactAccess, ArtifactArchiveError, ArtifactReference, ArtifactStore
from test_agent_runtime_boundary import settled


@pytest.mark.parametrize('failure', [None, 'capacity', 'changed_original'])
def test_real_receipt_archive_never_reexecutes_or_changes_result(tmp_path, failure):
    service, tool, runtime = demo_service(tmp_path)
    scope = AgentScope('fixture-archive-owner', 'local:fixture-archive')
    client = service.bind(scope)
    gate = {'file_access': True}
    try:
        handle = client.submit(demo_request(tool))
        assert settled(client, handle.task_id)['status'] == 'completed'
        result = client.result(handle.task_id)
        assert result['verification']['accepted'] is True
        artifact = result['artifacts'][0]
        assert artifact['source'] == 'executor_receipt' and artifact['result_valid'] is True
        before = service._get(scope, handle.task_id)
        calls = (len(runtime.calls), tool.calls)
        assert tool.calls == 1
        ref = ArtifactReference(scope, handle.task_id, handle.attempt, result['result_hash'], 0)

        def current_access(candidate):
            # 归档库不替代这些宿主判断；特别是 inspect grant 本身不隐含文件下载权。
            try:
                with service._lock:
                    task = service._get(candidate.scope, candidate.task_id)
                    service._grant(candidate.scope, task, 'inspect')
                    saved = service._result(candidate.scope, candidate.task_id)
                    if (candidate.attempt != task['execution_attempt']
                            or candidate.result_hash != saved['result_hash']
                            or candidate.artifact_index >= len(saved['artifacts'])):
                        return None
                    selected = saved['artifacts'][candidate.artifact_index]
                    if (selected.get('source') != 'executor_receipt' or selected.get('result_valid') is not True
                            or Path(selected['path']) != tool.path or not gate['file_access']):
                        return None
                    return selected
            except AgentBoundaryError:
                return None

        def resolve(candidate, operation):
            assert operation in ('archive', 'describe', 'read')
            selected = current_access(candidate)
            return None if selected is None else ArtifactAccess(
                selected, {'path': str(tmp_path)}, lambda: current_access(candidate) is not None)

        store = ArtifactStore(tmp_path / 'historical', resolve=resolve,
                              max_total_bytes=0 if failure == 'capacity' else None)
        assert store.describe(ref)['reason'] == 'artifact_not_archived'
        if failure == 'changed_original':
            tool.path.write_bytes(b'edited after successful business execution')
        description = store.archive(ref)
        if failure is None:
            assert description['downloadable']
            tool.path.unlink()
            assert store.read(ref) == (tool.path.name, b'standalone agent verified')
            assert store.archive(ref) == description
        else:
            reason = {'capacity': 'artifact_store_capacity', 'changed_original': 'artifact_changed_or_oversized'}[failure]
            assert description['reason'] == reason
            with pytest.raises(ArtifactArchiveError, match='artifact_not_archived'):
                store.read(ref)
        # 可读旧副本不让其他会话/尝试/产物序号继承访问权。
        for forged in (replace(ref, scope=AgentScope(scope.requester, 'local:other')),
                       replace(ref, attempt=ref.attempt + 1), replace(ref, artifact_index=1),
                       replace(ref, result_hash='c' * 64)):
            assert store.describe(forged)['reason'] == 'artifact_access_denied'
        gate['file_access'] = False
        assert store.describe(ref)['reason'] == 'artifact_access_denied'
        with pytest.raises(ArtifactArchiveError, match='artifact_access_denied'):
            store.read(ref)
        gate['file_access'] = True
        saved_authorize = service.authorize
        service.authorize = lambda *_: None
        assert store.archive(ref)['reason'] == 'artifact_access_denied'
        service.authorize = saved_authorize
        assert client.result(handle.task_id) == result
        assert service._get(scope, handle.task_id) == before
        assert (len(runtime.calls), tool.calls) == calls
    finally:
        service.coordinator.shutdown(wait=True)
        service.task_store.close()
