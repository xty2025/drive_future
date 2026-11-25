import importlib.util
import csv
import json
from pathlib import Path

import pytest
from omegaconf import OmegaConf

path = Path(__file__).resolve().parents[1] / 'scripts/evaluation/seed2_retest.py'
spec = importlib.util.spec_from_file_location('seed2_retest', path)
retest = importlib.util.module_from_spec(spec)
spec.loader.exec_module(retest)


@pytest.mark.parametrize('count,expected', [(65, [2]*31+[3]), (99, [3]*29+[4]*3)])
def test_every_experiment_is_assigned_once_and_pending_cases_follow_ready_cases(count, expected):
    cases = [{'id': str(i), 'reference_ready': i < count-8, 'estimated_weight': 12 if i == 0 else 1}
             for i in range(count)]
    slots = retest.distribute(cases)
    assigned = [case for slot in slots for case in slot['cases']]
    assert len(slots) == 32 and len(assigned) == len(set(assigned)) == count
    assert sorted(len(s['cases']) for s in slots) == expected
    for slot in slots:
        statuses = [cases[int(i)]['reference_ready'] for i in slot['cases']]
        assert statuses == sorted(statuses, reverse=True)


def test_old_synthetic_filter_is_trimmed_without_changing_real_navtest_or_agent(tmp_path):
    path = tmp_path / 'source.yaml'
    path.write_text('''train_test_split:
  data_split: test
  scene_filter:
    tokens:
    - abc
    - def
train_test_split_synthetic:
  scene_filter:
    tokens:
    - ignored1
    - ignored2
    log_names:
    - ignored_log
    has_route: true
  data_split: trainval_synthetic
agent:
  checkpoint_path: /weights/last.ckpt
  config:
    proposal_num: 64
    image_size: [1152, 672]
''')
    old = OmegaConf.load(path)
    new = retest.load_source_config(path)
    assert old.agent == new.agent
    assert old.train_test_split == new.train_test_split
    assert new.train_test_split_synthetic.scene_filter.tokens is None
    assert new.train_test_split_synthetic.scene_filter.log_names is None
    assert new.train_test_split_synthetic.scene_filter.has_route
    assert new.train_test_split_synthetic.data_split == 'trainval_synthetic'
    assert old.train_test_split_synthetic.scene_filter.tokens == ['ignored1', 'ignored2']


def test_node_rank_uses_dlc_environment_or_actual_pod_name(monkeypatch):
    for key in ['DRIVOR_RETEST_NODE_RANK', 'NODE_RANK', 'RANK']:
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setattr(retest.socket, 'gethostname', lambda: 'dlc-example-worker-3')
    assert retest.node_rank() == 4
    monkeypatch.setattr(retest.socket, 'gethostname', lambda: 'dlc-example-master-0')
    assert retest.node_rank() == 0
    monkeypatch.setenv('RANK', '7')
    assert retest.node_rank() == 7
    assert retest.node_rank(2) == 2


def test_only_complete_fp32_seed2_results_can_be_reused(tmp_path):
    path = tmp_path / '2026.10.31.00.00.00.csv'
    with path.open('w') as handle:
        writer = csv.DictWriter(handle, fieldnames=['token', 'valid', 'score'])
        writer.writeheader()
        for index in range(12146):
            writer.writerow({'token': f'{index:016x}', 'valid': True, 'score': .93})
        writer.writerow({'token': 'average', 'valid': True, 'score': .93})
    assert retest.result(tmp_path, require_seed=True) is None
    protocol = tmp_path / 'seed_protocol.json'
    metadata = {'protocol': retest.PROTOCOL, 'base_seed': 3, 'precision': '32-true'}
    protocol.write_text(json.dumps(metadata))
    assert retest.result(tmp_path, require_seed=True) is None
    metadata['base_seed'] = 2
    protocol.write_text(json.dumps(metadata))
    assert retest.result(tmp_path, require_seed=True)['valid_scenes'] == 12146
    path.write_text(path.read_text().replace('0.93', 'nan', 1))
    assert retest.result(tmp_path, require_seed=True) is None


@pytest.mark.parametrize('job_index', [4, 5])
def test_migrated_cases_can_run_on_additional_jobs_from_the_manifest(tmp_path, capsys, job_index):
    from types import SimpleNamespace
    path = tmp_path / 'manifest.json'
    path.write_text(json.dumps({'jobs': 6, 'assignments': [
        {'job_index': job_index, 'node_rank': 0, 'cases': ['pending']}],
        'cases': [{'id': 'pending', 'output': '/unchanged/result'}]}))
    assert retest.run_node(SimpleNamespace(manifest=path, job_index=job_index, node_rank=0, list_only=True)) == 0
    output = json.loads(capsys.readouterr().out)
    assert output['job_index'] == job_index and output['cases'][0]['output'] == '/unchanged/result'


@pytest.mark.parametrize('job_count,job_index,rank', [(4, 4, 0), (6, 6, 0), (6, 5, 8)])
def test_node_bounds_follow_manifest_job_count(tmp_path, job_count, job_index, rank):
    from types import SimpleNamespace
    path = tmp_path / 'manifest.json'
    path.write_text(json.dumps({'jobs': job_count}))
    with pytest.raises(ValueError, match='manifest'):
        retest.run_node(SimpleNamespace(manifest=path, job_index=job_index, node_rank=rank, list_only=True))
