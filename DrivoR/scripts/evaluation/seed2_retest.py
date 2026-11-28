"""Prepare and run independent 8-GPU navtest cases across four 8-node DLC jobs."""
import argparse
import copy
import csv
from datetime import datetime
import fcntl
import json
import math
import os
from pathlib import Path
import re
import socket
import subprocess
import sys
import time
from zoneinfo import ZoneInfo

from omegaconf import OmegaConf

DRIVOR = Path(__file__).resolve().parents[2]
PROJECT = DRIVOR.parent
PYTHON = '/cpfs29jb/data/zhaozc/miniconda3/envs/drive_future/bin/python'
PROTOCOL = 'navsim_scene_seed_v1'


def now():
    return datetime.now(ZoneInfo('Asia/Shanghai')).isoformat()


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + f'.{os.getpid()}.tmp')
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n')
    temporary.replace(path)


def final_csv(directory):
    files = sorted(Path(directory).glob('20*.csv'))
    return files[-1] if files else None


def result(directory, require_seed=False):
    directory = Path(directory)
    path = final_csv(directory)
    if not path:
        return None
    if require_seed:
        protocol = directory / 'seed_protocol.json'
        if not protocol.is_file():
            return None
        p = json.loads(protocol.read_text())
        if p.get('protocol') != PROTOCOL or p.get('base_seed') != 2 or p.get('precision') != '32-true':
            return None
    rows = list(csv.DictReader(path.open()))
    average = next((r for r in rows if r.get('token') == 'average'), None)
    scenes = [r for r in rows if r.get('token') != 'average']
    if (not average or len(scenes) != 12146 or len({r['token'] for r in scenes}) != 12146
            or any(r.get('valid', '').lower() != 'true' for r in scenes)):
        return None
    if any(not math.isfinite(float(r['score'])) for r in scenes):
        return None
    pdms = float(average['score']) * 100
    if not math.isfinite(pdms):
        return None
    return {'csv': str(path), 'pdms': pdms, 'valid_scenes': len(scenes)}


def catalog():
    """Use the recorded final runs, never intermediate-epoch sweeps or failed runs."""
    text = (DRIVOR / 'exp/ke/EXPERIMENT_RESULTS_SUMMARY.md').read_text()
    refs = dict(re.findall(r'^\[([^\]]+)\]:\s*(\S+)', text, re.M))
    cases = []
    for key, value in refs.items():
        if not re.fullmatch(r'(?:[ADT]\d{2}|F-[ADT]\d{2})-csv', key):
            continue
        case_id = key[:-4]
        cases.append({'id': case_id, 'series': 'main',
                      'training_scope': 'trainval' if case_id.startswith('F-') or case_id == 'D01' else 'navtrain',
                      'reference_eval_dir': str(Path(value).parent), 'reference_csv': value})
    assert len(cases) == 60, 'Main result table changed; review the case catalog'
    for directory in sorted((DRIVOR / 'exp/navtrain_half_ablations/ke').glob('eval*')):
        for run in directory.iterdir():
            if not run.is_dir() or not final_csv(run):
                continue
            variant = directory.name.removeprefix('eval_navtest_drivoR_half_')
            cases.append({'id': 'H-' + variant, 'variant': variant, 'series': 'original_half',
                          'training_scope': 'navtrain_half', 'reference_eval_dir': str(run),
                          'reference_csv': str(final_csv(run))})
    paths = json.loads((DRIVOR / 'exp/method17_half_ablations/output_paths.json').read_text())
    for item in paths:
        cases.append({'id': 'M17-' + item['variant'].removeprefix('method17_'),
                      'variant': item['variant'], 'series': 'method17_half', 'training_scope': 'navtrain_half',
                      'reference_eval_dir': item['evaluation'], 'train_output': item['training']})
    registry = json.loads((PROJECT / 'artifacts/dlc_workspace_26585/active_experiments.json').read_text())
    full = {}
    def visit(value):
        if isinstance(value, dict):
            variant = value.get('variant')
            if variant in ('method17_navtrain', 'method17_trainval') and value.get('eval_output'):
                full[variant] = value
            for child in value.values():
                visit(child)
        elif isinstance(value, list):
            for child in value:
                visit(child)
    visit(registry)
    assert len(full) == 2
    for variant, item in sorted(full.items()):
        cases.append({'id': 'FULL-' + variant, 'variant': variant, 'series': 'method17_full',
                      'training_scope': variant.removeprefix('method17_'),
                      'reference_eval_dir': item['eval_output'], 'train_output': item['train_output']})
    assert len(cases) == 99 and len({c['id'] for c in cases}) == 99
    assert len({c['reference_eval_dir'] for c in cases}) == 99
    for case in cases:
        case['reference_ready'] = bool(result(case['reference_eval_dir']))
        case['source_config'] = str(Path(case['reference_eval_dir']) / 'code/hydra/config.yaml')
        name = case.get('variant', case['id'])
        case['estimated_weight'] = 12 if 'mot' in name else (6 if 'wan' in name else (2 if 'method17' in name else 1))
    return cases


def scope_cases(cases, scope):
    if scope == 'all99':
        return cases
    if scope == 'main60':
        return [c for c in cases if c['series'] == 'main']
    if scope == 'trainonly_method17_65':
        return [c for c in cases if c['series'] == 'method17_half' or
                (c['series'] == 'main' and c['training_scope'] == 'navtrain')]
    raise ValueError(scope)


def distribute(cases):
    # Balanced case counts: 65 => 31 nodes x2 + one x3; 99 => 29 x3 + three x4.
    # Put completed references before waiting cases, and pair costly cases with cheaper ones.
    slots = [{'job_index': j, 'node_rank': n, 'cases': [], 'weight': 0} for j in range(4) for n in range(8)]
    for case in sorted(cases, key=lambda c: (not c['reference_ready'], -c['estimated_weight'], c['id'])):
        slot = min(slots, key=lambda s: (len(s['cases']), s['weight'], s['job_index'], s['node_rank']))
        slot['cases'].append(case['id'])
        slot['weight'] += case['estimated_weight']
    return slots


def prepare(args):
    all_cases = catalog()
    campaign = args.campaign or datetime.now(ZoneInfo('Asia/Shanghai')).strftime('seed2_%Y%m%d_%H%M%S')
    if not re.fullmatch(r'[A-Za-z0-9_-]+', campaign):
        raise ValueError('Campaign must be a simple directory name')
    directory = DRIVOR / 'exp/seed2_retest' / campaign
    directory.mkdir(parents=True, exist_ok=False)
    write_json(directory / 'catalog.json', all_cases)
    for scope in ['all99', 'main60', 'trainonly_method17_65']:
        cases = copy.deepcopy(scope_cases(all_cases, scope))
        for case in cases:
            case['output'] = str(Path(case['reference_eval_dir']) / campaign)
        manifest = {'campaign': campaign, 'scope': scope, 'created_at': now(), 'seed': 2,
                    'precision': '32-true', 'jobs': 4, 'nodes_per_job': 8, 'gpus_per_node': 8,
                    'score_workers': 32, 'reference_wait_hours': 72, 'retain_seconds': 86400,
                    'cases': cases, 'assignments': distribute(cases)}
        write_json(directory / (scope + '.json'), manifest)
    print(directory)


def evaluation_environment(output):
    env = {k: v for k, v in os.environ.items() if not k.startswith(('DRIVOR_', 'TORCHELASTIC_'))}
    for key in ['LOCAL_RANK', 'LOCAL_WORLD_SIZE', 'RANK', 'WORLD_SIZE', 'NODE_RANK', 'GROUP_RANK',
                'GROUP_WORLD_SIZE', 'ROLE_RANK', 'ROLE_WORLD_SIZE', 'MASTER_ADDR', 'MASTER_PORT']:
        env.pop(key, None)
    data = str(PROJECT / 'data/navsim')
    env.update(OPENSCENE_DATA_ROOT=data, NAVSIM_EXP_ROOT=str(DRIVOR / 'exp'),
        NAVSIM_DEVKIT_ROOT=str(DRIVOR), SUBSCORE_PATH=str(Path(output) / 'predictions'),
        NUPLAN_MAPS_ROOT=data + '/maps', NUPLAN_MAP_VERSION='nuplan-maps-v1.0',
        PYTHONPATH=str(DRIVOR) + ':' + str(DRIVOR / 'nuplan-devkit') + ':' + env.get('PYTHONPATH', ''),
        CUDA_VISIBLE_DEVICES='0,1,2,3,4,5,6,7', OMP_NUM_THREADS='1', MKL_NUM_THREADS='1',
        OPENBLAS_NUM_THREADS='1', NUMEXPR_NUM_THREADS='1', PYTHONDONTWRITEBYTECODE='1',
        HYDRA_FULL_ERROR='1', PYTHONUNBUFFERED='1', TOKENIZERS_PARALLELISM='false',
        NAVSIM_OSS_IMAGE_CACHE_DIR=str(DRIVOR / 'exp/oss_image_cache'),
        NAVSIM_OSS_CONFIG_PATH=os.environ.get('NAVSIM_OSS_CONFIG_PATH', '/mnt/human/shixi/human/oss_config.json'),
        NAVSIM_OSS_SENSOR_BLOBS_PATH=os.environ.get('NAVSIM_TEST_OSS_SENSOR_BLOBS_PATH',
            'oss://ofasys-multimodal-wlcb-5-toshanghai/anonymous_driving/autonomousvision_navsim/1/download_test/unzip/test_sensor_blobs/test'))
    return env


def load_source_config(path):
    """Avoid parsing unused million-token synthetic training filters in old eval snapshots.

    run_pdm_score_multi_gpu only consumes train_test_split (real navtest).
    Keep every model/scoring field and the real split unchanged; retain the
    synthetic split's other metadata so any scalar interpolation still works.
    """
    section, skip_indent = None, None
    lines = []
    for line in Path(path).open():
        top = re.match(r'^([A-Za-z_][\w]*):', line)
        if top:
            section, skip_indent = top[1], None
        if section == 'train_test_split_synthetic':
            stripped = line.lstrip()
            indent = len(line) - len(stripped)
            if skip_indent is not None:
                if not stripped.strip() or indent > skip_indent or (indent == skip_indent and stripped.startswith('-')):
                    continue
                skip_indent = None
            key = re.match(r'^(\s+)(tokens|log_names):', line)
            if key:
                lines.append(key[1] + key[2] + ': null\n')
                skip_indent = len(key[1])
                continue
        lines.append(line)
    return OmegaConf.create(''.join(lines))


def prepare_case_config(case, manifest, output):
    # Copy the configuration actually used for this checkpoint, not today's agent YAML defaults.
    cfg = load_source_config(case['source_config'])
    cfg.seed = 2
    cfg.output_dir = str(output)
    cfg.experiment_name = case['id'].replace('-', '_')
    cfg.experiment_uid = manifest['campaign']
    cfg.navsim_log_path = str(PROJECT / 'data/navsim/navsim_logs/test')
    cfg.sensor_blobs_path = str(PROJECT / 'data/navsim/sensor_blobs/test')
    cfg.metric_cache_path = str(PROJECT / 'data/metric_cache_navtest')
    cfg.agent.score_worker = None
    cfg.trainer.params.precision = '32-true'
    cfg.trainer.params.num_nodes = 1
    cfg.trainer.params.devices = 8
    cfg.trainer.params.strategy = 'ddp'
    cfg.trainer.params.logger = False
    cfg.dataloader.params.batch_size = 1
    cfg.dataloader.params.num_workers = 4
    cfg.worker = {'_target_': 'nuplan.planning.utils.multithreading.worker_parallel.SingleMachineParallelExecutor',
                  '_convert_': 'all', 'use_process_pool': True, 'max_workers': manifest['score_workers']}
    cfg.hydra = {'run': {'dir': str(output)}, 'output_subdir': 'code/hydra', 'job': {'chdir': False}}
    config_dir = output / 'input_config'
    config_dir.mkdir(parents=True, exist_ok=True)
    OmegaConf.save(cfg, config_dir / 'config.yaml')
    return cfg, config_dir


def run_case(case, manifest, dry_run=False):
    output = Path(case['output'])
    output.mkdir(parents=True, exist_ok=True)
    with (output / '.retest.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        existing = result(output, require_seed=True)
        if existing:
            return {'id': case['id'], 'status': 'already_completed', **existing}
        deadline = time.monotonic() + manifest['reference_wait_hours'] * 3600
        while not result(case['reference_eval_dir']) or not Path(case['source_config']).is_file():
            if dry_run:
                return {'id': case['id'], 'status': 'waiting_reference', 'source_config': case['source_config']}
            if time.monotonic() >= deadline:
                raise TimeoutError('Original final training/evaluation is not complete: ' + case['id'])
            write_json(output / 'retest_status.json', {'id': case['id'], 'status': 'waiting_reference', 'updated_at': now()})
            time.sleep(30)
        cfg, config_dir = prepare_case_config(case, manifest, output)
        checkpoint = Path(str(cfg.agent.checkpoint_path))
        if not checkpoint.is_file():
            raise FileNotFoundError(checkpoint)
        command = [PYTHON, '-u', '-m', 'torch.distributed.run', '--standalone', '--nnodes=1', '--nproc_per_node=8',
                   str(DRIVOR / 'navsim/planning/script/run_pdm_score_multi_gpu.py'),
                   '--config-path', str(config_dir), '--config-name', 'config']
        receipt = {'id': case['id'], 'status': 'prepared' if dry_run else 'running', 'started_at': now(),
                   'seed': 2, 'checkpoint': str(checkpoint), 'source_config': case['source_config'],
                   'output': str(output), 'command': command}
        write_json(output / 'retest_status.json', receipt)
        if dry_run:
            return receipt
        with (output / 'launch.log').open('a') as log:
            rc = subprocess.call(command, cwd=DRIVOR, env=evaluation_environment(output), stdout=log, stderr=subprocess.STDOUT)
        final = result(output, require_seed=True)
        receipt.update(finished_at=now(), exit_code=rc, status='completed' if rc == 0 and final else 'failed')
        if final:
            receipt.update(final)
            (output / 'pdms_summary.txt').write_text(
                f"seed=2 precision=32-true PDMS={final['pdms']:.6f} valid=12146/12146\n"
                f"checkpoint={checkpoint}\ncsv={final['csv']}\n")
        write_json(output / 'retest_status.json', receipt)
        if receipt['status'] != 'completed':
            raise RuntimeError('Evaluation failed; see ' + str(output / 'launch.log'))
        return receipt


def node_rank(explicit=None):
    if explicit is not None:
        return explicit
    for name in ['DRIVOR_RETEST_NODE_RANK', 'NODE_RANK', 'RANK']:
        if name in os.environ:
            return int(os.environ[name])
    host = socket.gethostname()
    if host.endswith('-master-0'):
        return 0
    match = re.search(r'-worker-(\d+)$', host)
    if match:
        return int(match[1]) + 1
    raise ValueError('Cannot determine DLC node rank; set DRIVOR_RETEST_NODE_RANK=0..7')


def run_node(args):
    manifest_path = args.manifest.resolve()
    manifest = json.loads(manifest_path.read_text())
    rank = node_rank(args.node_rank)
    if args.job_index not in range(int(manifest['jobs'])) or rank not in range(8):
        raise ValueError('Job index must match the manifest; node rank must be 0..7')
    assignment = next(x for x in manifest['assignments'] if x['job_index'] == args.job_index and x['node_rank'] == rank)
    cases = {c['id']: c for c in manifest['cases']}
    if args.list_only:
        print(json.dumps({'job_index': args.job_index, 'node_rank': rank, 'cases': [cases[k] for k in assignment['cases']]}, ensure_ascii=False, indent=2))
        return 0
    session = os.environ.get('PAI_JOB_ID') or re.sub(r'-(master|worker)-\d+$', '', socket.gethostname())
    state_dir = manifest_path.parent / ('job' + str(args.job_index + 1)) / session
    state_dir.mkdir(parents=True, exist_ok=True)
    state_path = state_dir / f'node{rank}.json'
    state = {'job_index': args.job_index, 'node_rank': rank, 'session': session,
             'hostname': socket.gethostname(), 'started_at': now(), 'results': []}
    with (state_dir / f'node{rank}.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        for case_id in assignment['cases']:
            state.update(phase='running_case', current_case=case_id, updated_at=now())
            write_json(state_path, state)
            print(f'[{now()}] DLC {args.job_index+1}, node {rank}: {case_id}', flush=True)
            try:
                item = run_case(cases[case_id], manifest, dry_run=args.dry_run)
            except Exception as error:
                item = {'id': case_id, 'status': 'failed', 'error': str(error)}
            state['results'].append(item)
            write_json(state_path, state)
        failed = any(x['status'] == 'failed' for x in state['results'])
        state.update(phase='node_finished', finished_at=now(), exit_code=int(failed))
        write_json(state_path, state)
        if args.dry_run:
            return int(failed)
        # No node, especially master, may exit while peer evaluations still run.
        ready_path = state_dir / 'all_nodes_finished.json'
        while not ready_path.exists():
            peers = [state_dir / f'node{i}.json' for i in range(8)]
            if rank == 0 and all(p.is_file() and json.loads(p.read_text()).get('phase') == 'node_finished' for p in peers):
                nodes = {json.loads(p.read_text())['hostname']: i for i, p in enumerate(peers)}
                control = state_dir / 'retention_control.json'
                write_json(control, {'enabled': True, 'state_root': str(state_dir / 'retention'),
                    'jobs': [{'job_id': session, 'nodes': nodes, 'gpus_per_node': 8,
                              'retain_seconds': args.retain_seconds}]})
                write_json(ready_path, {'at': now(), 'retention_control': str(control)})
                break
            time.sleep(10)
        ready = json.loads(ready_path.read_text())
        # Reuse the existing controllable retention/continuation hook.
        rc = subprocess.call([sys.executable, str(PROJECT / 'environment/dlc_tail_once.py'),
                              '--control', ready['retention_control']])
        return max(int(failed), rc)


def status(args):
    manifest = json.loads(args.manifest.read_text())
    deployment = json.loads((args.manifest.parent / 'deployment.json').read_text())
    cases = {c['id']: c for c in manifest['cases']}
    parts = []
    for job in deployment['jobs']:
        nodes, completed, failed = [], 0, 0
        for rank in range(8):
            path = Path(job['batch_state_dir']) / f'node{rank}.json'
            node = json.loads(path.read_text()) if path.exists() else {}
            results = node.get('results', [])
            completed += sum(x.get('status') in ('completed', 'already_completed') for x in results)
            failed += sum(x.get('status') == 'failed' for x in results)
            phase = node.get('phase', 'waiting_predecessor')
            current = node.get('current_case') if phase == 'running_case' else None
            if current:
                receipt = Path(cases[current]['output']) / 'retest_status.json'
                if receipt.exists():
                    phase = json.loads(receipt.read_text()).get('status', phase)
            nodes.append({'rank': rank, 'phase': phase, 'current_case': current, 'finished_cases': len(results)})
        ready = Path(job['batch_retention_state']) / 'ready.json'
        retention = json.loads(ready.read_text()) if ready.exists() else None
        parts.append({'part': job['part'], 'job_id': job['job_id'], 'total_cases': job['case_count'],
                      'completed_cases': completed, 'failed_cases': failed, 'nodes': nodes, 'retention': retention})
    print(json.dumps({'checked_at': now(), 'total_cases': len(cases),
                      'completed_cases': sum(x['completed_cases'] for x in parts), 'parts': parts},
                     ensure_ascii=False, indent=2))
    return 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='command', required=True)
    prep = sub.add_parser('prepare')
    prep.add_argument('--campaign')
    progress = sub.add_parser('status')
    progress.add_argument('--manifest', type=Path, required=True)
    node = sub.add_parser('run-node')
    node.add_argument('--manifest', type=Path, required=True)
    node.add_argument('--job-index', type=int, required=True)
    node.add_argument('--node-rank', type=int)
    node.add_argument('--list-only', action='store_true')
    node.add_argument('--dry-run', action='store_true')
    node.add_argument('--retain-seconds', type=int, default=int(os.environ.get('DRIVOR_RETEST_RETAIN_SECONDS', '86400')))
    args = parser.parse_args()
    if args.command == 'prepare':
        return prepare(args)
    return status(args) if args.command == 'status' else run_node(args)


if __name__ == '__main__':
    raise SystemExit(main())
