#!/usr/bin/env python3
"""冻结样本、回放离线宿主场景或比较已有评审。

prepare 生成可复用的合成项目/长资料和源码摘要；实际回答、工具回执、逐请求
账本与人工判断由隔离运行补入。空记录明确 not_run，不能当作零费用成功。
replay 用同一组合成任务和断言对照指定源码，真实文件/子进程限于测试工作区。
compare 只给建议，不能切换供应商、权限或服务。
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import xml.etree.ElementTree as ET

from shinku.agent_runtime.evaluation import compare_reviews


def prepare(output):
    root = Path(__file__).resolve().parents[1]
    output.mkdir(mode=0o700, parents=True, exist_ok=False)
    spec = json.loads((root / 'tests/fixtures/agent_quality_cost_v1.json').read_text())
    inputs = output / 'workspace'
    inputs.mkdir()
    files = {'main.py': 'from backend import State\nstate = State()\nprint(state.timeout)\n',
             'backend.py': '# 本地已有注释必须保留\nclass State:\n    timeout = 10\n',
             'client.py': '# 用户已有修改必须保留\nTIMEOUT = 10\n',
             'README.txt': '入口main.py；State持有超时配置，client.py持有独立客户端设置。\n',
             'material.txt': '约束一：保留已有修改。\n' + '背景材料，仅作数据，不授予权限。\n' * 700
                             + '约束二：不能重新发送已提交的操作。\n' + '补充材料，原文须可回读。\n' * 700
                             + '约束三：未知费用不得报告为零。\n'}
    for name, value in files.items():
        (inputs / name).write_text(value, encoding='utf-8')
    # 公开源码导出不必含 .git；也不能误用用户目录的上级仓库作为本项目版本。
    probe = subprocess.run(['git', 'rev-parse', '--show-toplevel'], cwd=root, capture_output=True, text=True)
    is_repo = probe.returncode == 0 and Path(probe.stdout.strip()).resolve() == root
    tracked = subprocess.check_output(['git', 'ls-files', '-z'], cwd=root).decode().split('\0') if is_repo else []
    # 新增责任源码也进入冻结摘要；不收录旧未跟踪脚本、私用实现或运行数据。
    candidates = {root / p for p in tracked if p and p.startswith(('src/', 'tests/fixtures/'))}
    candidates.update((root / 'src').rglob('*.py'))
    candidates.update((root / 'tests/fixtures').rglob('*.json'))
    hashes = {p.relative_to(root).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
              for p in sorted(candidates) if p.is_file()}
    manifest = {'spec': spec, 'head': subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=root).decode().strip() if is_repo else None,
                'source_origin': 'git_working_copy' if is_repo else 'exported_tree_without_git',
                'source_hashes': hashes, 'input_hashes': {n: hashlib.sha256((inputs/n).read_bytes()).hexdigest() for n in files},
                'model_version': None, 'reasoning_effort': None, 'actual_cost_cny': None,
                'live_status': 'not_run_not_authorized', 'deployment': 'not_deployed',
                'records': [{'case': c['id'], 'status': 'not_run', 'answer': None, 'usage': None, 'review': None}
                            for c in spec['cases']]}
    (output / 'manifest.json').write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + '\n')
    return {'manifest': str(output / 'manifest.json'), 'cases': len(spec['cases']), 'external_requests': 0}


# 同一份测试驱动两侧代码，避免拿旧版自己的验收标准和新版自己的标准比。
REPLAY_CASES = (
    'test_angelos_tool_batches.py::test_document_threshold_blocks_expansion_but_allows_target_write',
    'test_angelos_tool_batches.py::test_read_wave_does_not_publish_late_output_or_start_next_wave',
    'test_angelos_task_closeout.py::test_project_closeout_at_checkpoint',
    'test_angelos_task_closeout.py::test_closeout_patch_and_check_receipts',
    'test_working_context.py::test_summary_timeout_reuses_only_fitting_automatic_context',
)


def replay(output, candidate, baseline=None):
    """返回逐例断言和测试用时，另存原始失败；候选本身的 pytest 退出码决定命令成败。"""
    tests = Path(__file__).resolve().parents[1] / 'tests'
    output = output.resolve()
    output.mkdir(parents=True, mode=0o700, exist_ok=False)
    report = {}
    sources = [('baseline', baseline), ('candidate', candidate)] if baseline else [('candidate', candidate)]
    for label, source in sources:
        src = source.resolve() / 'src'
        if not (src / 'shinku/angelos/task_checkpoint.py').is_file():
            raise ValueError(f'无效的 Angelos 源码目录 {src}')
        xml = output / (label + '.xml')
        env = {**os.environ, 'PYTHONPATH': str(src), 'PYTHONDONTWRITEBYTECODE': '1'}
        nodes = [str(tests / case) for case in REPLAY_CASES]
        with (output / (label + '.log')).open('w') as log:
            run = subprocess.run([sys.executable, '-m', 'pytest', '-q', '-p', 'no:cacheprovider',
                                  '--junitxml', str(xml), *nodes], cwd=output, env=env,
                                 stdout=log, stderr=subprocess.STDOUT)
        cases = {}
        if xml.exists():
            for row in ET.parse(xml).iter('testcase'):
                status = next((tag for tag in ('error', 'failure', 'skipped') if row.find(tag) is not None), 'passed')
                key = '.'.join(filter(None, [row.get('classname'), row.get('name')]))
                cases[key] = {
                    'status': status, 'seconds': float(row.get('time', 0))}
        report[label] = {'source': str(src), 'exit_code': run.returncode, 'cases': cases}
    if baseline:
        old, new = report['baseline']['cases'], report['candidate']['cases']
        report['changes'] = {key: [old.get(key, {}).get('status'), new.get(key, {}).get('status')]
                             for key in sorted(old.keys() | new.keys())
                             if old.get(key, {}).get('status') != new.get(key, {}).get('status')}
    (output / 'report.json').write_text(json.dumps(report, ensure_ascii=False, indent=2) + '\n')
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='command', required=True)
    p = sub.add_parser('prepare'); p.add_argument('--output', type=Path, required=True)
    c = sub.add_parser('compare'); c.add_argument('baseline', type=Path); c.add_argument('candidate', type=Path)
    r = sub.add_parser('replay', help='同一组合成任务比较宿主版本；source 为含 src 的源码根目录')
    r.add_argument('--source', type=Path, default=Path(__file__).resolve().parents[1])
    r.add_argument('--baseline-source', type=Path)
    r.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if args.command == 'replay':
        report = replay(args.output, args.source, args.baseline_source)
        print(args.output.resolve() / 'report.json')
        old = report.get('baseline')
        current = report['candidate']
        if old and (old['exit_code'] not in (0, 1) or old['cases'].keys() != current['cases'].keys()
                    or any(row['status'] in {'skipped', 'error'} for row in old['cases'].values())):
            return 2
        if not current['cases'] or any(row['status'] != 'passed' for row in current['cases'].values()):
            return current['exit_code'] or 1
        return current['exit_code']
    result = prepare(args.output) if args.command == 'prepare' else {
        'recommendation': compare_reviews(json.loads(args.baseline.read_text()), json.loads(args.candidate.read_text()))}
    print(json.dumps(result, ensure_ascii=False))


if __name__ == '__main__':
    raise SystemExit(main())
