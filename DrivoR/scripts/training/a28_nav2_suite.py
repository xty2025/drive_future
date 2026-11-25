"""Train the reproduced A28 with the official DrivoR Nav2 recipe, then score it.

The user selected the six-head PDMS training recipe. Official NAVSIM main is
used for end-to-end EPDMS evaluation after the tenth training epoch.
"""

import argparse
from datetime import datetime
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import re
import shutil
import signal
import subprocess
import sys
import time
import traceback
from zoneinfo import ZoneInfo


ROOT = Path('/cpfs29jb/data/zhaozc/project/drive_future')
DRIVOR = ROOT / 'DrivoR'
MAIN = DRIVOR / 'navsim_main'
PREVIOUS = ROOT / 'artifacts/a28_navsim_main_epdms_20261106'
LAUNCHER = DRIVOR / 'scripts/training/run_drivor_a28_nav2_official_training.sh'
EXPECTED_MAIN = '0a380a9063d7162ec93d0f51e9990ebac585f720'
EXPERIMENT = 'training_drivoR_a28_nav2_official_10epochs'
TAG = 'a28_nav2_official'


def save_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False))
    temporary.replace(path)


def source_digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def differences(before, after, prefix=''):
    if isinstance(before, dict) and isinstance(after, dict):
        result = []
        for key in sorted(set(before) | set(after)):
            name = f'{prefix}.{key}' if prefix else key
            if key not in before or key not in after:
                result.append({'key': name, 'before': before.get(key), 'after': after.get(key)})
            else:
                result.extend(differences(before[key], after[key], name))
        return result
    return [] if before == after else [{'key': prefix, 'before': before, 'after': after}]


def environment(run_id):
    env = os.environ.copy()
    for name in ('RANK', 'LOCAL_RANK', 'WORLD_SIZE', 'NODE_RANK', 'TORCHELASTIC_RUN_ID'):
        env.pop(name, None)
    env.update(DRIVOR_RUN_ID=run_id, NNODES='1', NPROC_PER_NODE='8',
               PYTHONUNBUFFERED='1', PYTHONDONTWRITEBYTECODE='1',
               MASTER_ADDR='127.0.0.1', MASTER_PORT='29786',
               OMP_NUM_THREADS='1', MKL_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1',
               NUMEXPR_NUM_THREADS='1', TOKENIZERS_PARALLELISM='false')
    return env


def preflight(out, run_id, env, reuse_resolved=False):
    import yaml
    from omegaconf import OmegaConf

    commit = subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=MAIN, text=True).strip()
    assert commit == EXPECTED_MAIN, (commit, EXPECTED_MAIN)
    resolved_path = out / 'resolved_training.yaml'
    if reuse_resolved:
        checked = list((DRIVOR / 'navsim/planning/script/config').rglob('*.yaml')) + [LAUNCHER]
        assert all(path.stat().st_mtime_ns <= resolved_path.stat().st_mtime_ns for path in checked)
        content = resolved_path.read_text()
    else:
        query = subprocess.run(['bash', str(LAUNCHER), '--cfg', 'job', '--resolve'],
                               cwd=DRIVOR, env=env, capture_output=True, text=True)
        (out / 'configuration.stderr.log').write_text(query.stderr)
        if query.returncode:
            raise RuntimeError('Hydra configuration failed: ' + query.stderr[-5000:])
        content = query.stdout
        resolved_path.write_text(content)
    cfg = yaml.load(content, Loader=yaml.CSafeLoader)
    assert cfg['experiment_uid'] == run_id
    assert cfg['seed'] == 2 and cfg['trainer']['params']['max_epochs'] == 10
    assert cfg['train_test_split']['data_split'] == 'trainval'
    assert cfg['runtime']['training_data_scope'] == 'navtrain'
    assert cfg['runtime']['validation_is_training_subset'] is False
    assert cfg['auto_resume'] is False and cfg['train_ckpt_path'] is None
    assert cfg['agent']['checkpoint_path'] == ''
    assert cfg['agent']['config']['future_register']['init_checkpoint'] is None
    batch = cfg['dataloader']['params']['batch_size']
    world = cfg['agent']['num_gpus']
    accumulation = cfg['trainer']['params']['accumulate_grad_batches']
    assert (batch, world, accumulation) == (1, 8, 8)
    assert cfg['agent']['accumulate_grad_batches'] == accumulation
    assert batch * world * accumulation == 64
    assert cfg['agent']['lr_args']['base_lr'] == 0.0002
    assert cfg['agent']['scheduler_args']['num_epochs'] == 10

    old_plan = json.loads((PREVIOUS / 'plan.json').read_text())
    old_training_config = Path(old_plan['models']['reproduction']['checkpoint']).parents[3] / 'code/hydra/config.yaml'
    assert old_training_config.is_file(), old_training_config
    # The saved job contains >100k token/log rows. Only these sections can
    # participate in the saved agent's interpolation, so avoid instantiating
    # the full historical token list in OmegaConf a second time.
    sections = []
    active = False
    for line in old_training_config.read_text().splitlines():
        match = re.match(r'^(\w+):', line)
        if match:
            active = match[1] in ('agent', 'worker', 'trainer', 'dataloader')
        if active:
            sections.append(line)
    old = OmegaConf.create(yaml.load('\n'.join(sections), Loader=yaml.CSafeLoader))
    baseline_env = {'NAVSIM_EXP_ROOT': str(DRIVOR / 'exp/action_dit_method17_gapfill'),
                    'OPENSCENE_DATA_ROOT': str(ROOT / 'data/navsim'),
                    'DRIVOR_DIVERSE8_FRAMES_ROOT': str(DRIVOR / 'exp/world4scorer_data/frames_diverse8'),
                    'DRIVOR_DINOV3_VITL_WEIGHTS': str(DRIVOR / 'weights/dinov3/vitl16/model.safetensors')}
    previous_env = {key: os.environ.get(key) for key in baseline_env}
    os.environ.update(baseline_env)
    try:
        old_config = OmegaConf.to_container(old.agent.config, resolve=True)
    finally:
        for key, value in previous_env.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value
    diff = differences(old_config, cfg['agent']['config'])
    allowed = {'noc', 'dac', 'ddc', 'ttc', 'ep', 'comfort'}
    unexpected = [item for item in diff if item['key'] not in allowed]
    assert not unexpected, f'A28 configuration differs beyond proposal ranking: {unexpected}'
    assert [cfg['agent']['config'][key] for key in ('noc', 'dac', 'ddc', 'ttc', 'ep', 'comfort')] == [10, 13, 6, 14, 15, 2]

    pretrained = Path(cfg['agent']['config']['action_dit']['pretrained_path'])
    image_weights = DRIVOR / 'weights/dinov3/vitl16/model.safetensors'
    cache = ROOT / 'data/metric_cache_navtrain'
    assert pretrained.is_file() and image_weights.is_file()
    assert cache.is_dir() and (cache / 'metadata').is_dir()
    assert (ROOT / 'data/metric_cache_navtest_v2').is_dir()
    assert (ROOT / 'data/metric_cache_navhard_two_stage').is_dir()
    assert Path(cfg['agent']['config']['pseudo_expert']['path']).is_dir()
    assert Path(cfg['agent']['config']['future_register']['frames_root']).is_dir()

    files = list((DRIVOR / 'navsim/agents/drivoR_action_dit').glob('*.py'))
    files += list((DRIVOR / 'navsim/agents/drivoR_action_dit_register').glob('*.py'))
    files += list((DRIVOR / 'navsim/agents/drivoR/score_module').glob('*.py'))
    files += [DRIVOR / 'navsim/planning/script/run_training.py',
              DRIVOR / 'navsim/planning/training/agent_lightning_module.py',
              LAUNCHER, Path(__file__)]
    snapshot = out / 'source_snapshot'
    digests = {}
    for path in files:
        relative = path.relative_to(DRIVOR)
        target = snapshot / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(path, target)
        digests[str(relative)] = source_digest(path)
    recipe = {'official_main_commit': commit, 'run_id': run_id,
              'a28_baseline': 'gapfill_original_pretrained_rope',
              'initialization': 'Original generic ActionDiT + DINOv3 pretrained weights; fresh A28 driving parameters',
              'driving_checkpoint_initialization': None, 'epochs': 10,
              'expected_train_scenes': 85109, 'expected_validation_scenes': 18179,
              'training_data_scope': 'navtrain', 'validation_used_for_training': False,
              'micro_batch_per_gpu': batch, 'gpus': world, 'gradient_accumulation': accumulation,
              'effective_batch': batch * world * accumulation, 'base_lr': 0.0002,
              'training_precision': 'bf16-mixed', 'evaluation_precision': 'FP32',
              'training_supervision': ['NC', 'DAC', 'EP', 'TTC', 'Comfort', 'DDC'],
              'training_oracle': 'DrivoR PDMS train_pdm_scorer, unchanged',
              'proposal_ranking': {'NC': 10, 'DAC': 13, 'DDC': 6, 'TTC': 14, 'EP': 15, 'Comfort': 2},
              'a28_config_changes': diff, 'source_sha256': digests,
              'pretrained_action_dit': str(pretrained), 'pretrained_vision': str(image_weights),
              'training_metric_cache': str(cache),
              'torch_load_policy': 'weights_only=True for explicit checkpoint reads',
              'gpu_placeholder_policy': 'Suspend only the exact eight previously identified placeholders; restore after training and evaluation or failure'}
    save_json(out / 'recipe.json', recipe)
    return cfg, recipe


def gpu_ownership(out):
    spec = importlib.util.spec_from_file_location('a28_nav2_gpu_ownership', PREVIOUS / 'gpu_ownership.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    module.OUT = out
    module.STATE = out / 'gpu_placeholders.json'
    return module


def evaluate(out, checkpoint, config_path, workers):
    evaluation = out / 'evaluation'
    evaluation.mkdir(exist_ok=True)
    for name in ('common.py', 'a28_direct_agent.py', 'local_gpu_worker.py', 'direct_score.py',
                 'navhard_filename_to_token.json', 'navhard_token_mapping.audit.json'):
        shutil.copy2(PREVIOUS / name, evaluation / name)
    plan = {'official_commit': EXPECTED_MAIN,
            'models': {TAG: {'checkpoint': str(checkpoint), 'eval_config': str(config_path)}}}
    save_json(evaluation / 'plan.json', plan)
    (evaluation / 'evaluate_one.py').write_text(
        'import argparse, signal\n'
        'def stop(signum, frame):\n'
        '    raise KeyboardInterrupt("Evaluation interrupted")\n'
        'signal.signal(signal.SIGTERM, stop)\n'
        'from direct_score import run\n'
        'parser = argparse.ArgumentParser()\n'
        'parser.add_argument("--split", required=True)\n'
        'parser.add_argument("--workers", type=int, required=True)\n'
        'args = parser.parse_args()\n'
        f'result = run({TAG!r}, args.split, args.workers)\n'
        'raise SystemExit(0 if result["success"] else 1)\n')
    env = os.environ.copy()
    env['PYTHONPATH'] = ':'.join(map(str, (MAIN, DRIVOR / 'nuplan-devkit', evaluation)))
    for split in ('navtest', 'navhard'):
        with (out / f'evaluate_{split}.log').open('w') as log:
            command = [sys.executable, '-u', str(evaluation / 'evaluate_one.py'),
                       '--split', split, '--workers', str(workers)]
            child = subprocess.Popen(command, cwd=DRIVOR, env=env, stdin=subprocess.DEVNULL,
                                     stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
            try:
                returncode = child.wait()
            except BaseException:
                os.killpg(child.pid, signal.SIGTERM)
                try:
                    child.wait(timeout=30)
                except subprocess.TimeoutExpired:
                    os.killpg(child.pid, signal.SIGKILL)
                    child.wait()
                raise
            assert returncode == 0, f'EPDMS evaluation failed: {split}; see evaluate_{split}.log'
    import numpy as np
    import pandas as pd
    results = {}
    for split, expected in (('navtest', 12146), ('navhard', 5912)):
        result = json.loads((evaluation / f'{TAG}_{split}.direct.status.json').read_text())
        assert result['success'] and result['valid'] == result['unique_tokens'] == expected
        frame = pd.read_csv(result['csv'])
        summary = frame['token'].isin(('average_all_frames', 'extended_pdm_score_combined',
                                      'extended_pdm_score_stage_one', 'extended_pdm_score_stage_two'))
        assert np.isfinite(frame.loc[~summary, 'score'].to_numpy(dtype=float)).all()
        assert np.isfinite(result['epdms'])
        results[split] = result
    save_json(out / 'results.json', results)
    return results


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--run-id', default='a28_nav2_official_seed2_' + datetime.now(ZoneInfo('Asia/Shanghai')).strftime('%Y%m%d_%H%M%S'))
    parser.add_argument('--eval-workers', type=int, default=32)
    parser.add_argument('--preflight-only', action='store_true')
    parser.add_argument('--reuse-resolved', action='store_true',
                        help='Recheck an already composed configuration after a preflight-only failure')
    parser.add_argument('--use-preflight', action='store_true',
                        help='Reuse a passed preflight only when its sources and configuration files are unchanged')
    args = parser.parse_args()
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=True)
    env = environment(args.run_id)
    if args.use_preflight:
        import yaml
        recipe = json.loads((out / 'recipe.json').read_text())
        resolved_path = out / 'resolved_training.yaml'
        cfg = yaml.load(resolved_path.read_text(), Loader=yaml.CSafeLoader)
        assert recipe['run_id'] == args.run_id and recipe['epochs'] == 10
        for relative, digest in recipe['source_sha256'].items():
            assert source_digest(DRIVOR / relative) == digest, f'Source changed since preflight: {relative}'
        config_root = DRIVOR / 'navsim/planning/script/config'
        assert all(path.stat().st_mtime_ns <= resolved_path.stat().st_mtime_ns
                   for path in config_root.rglob('*.yaml')), 'Configuration changed since preflight'
    else:
        cfg, recipe = preflight(out, args.run_id, env, args.reuse_resolved)
    print('Preflight passed: reproduced A28, fresh driving initialization, Nav2 10 epochs, effective batch 64.', flush=True)
    if args.preflight_only:
        return
    status_path = out / 'status.json'
    assert not status_path.exists(), 'Use a new output directory for an independent training run'
    status = {'run_id': args.run_id, 'pid': os.getpid(), 'started_at': time.time(),
              'finished': False, 'stage': 'claiming_gpus', 'recipe': str(out / 'recipe.json')}
    save_json(status_path, status)
    owner = gpu_ownership(out)
    child = None

    def interrupted(signum, frame):
        raise KeyboardInterrupt(f'Nav2 suite interrupted by signal {signum}')

    signal.signal(signal.SIGTERM, interrupted)
    signal.signal(signal.SIGINT, interrupted)
    try:
        owner.suspend()
        command = ['bash', str(LAUNCHER)]
        status.update(stage='training', training_command=command, training_output=cfg['output_dir'])
        with (out / 'training.log').open('w') as log:
            child = subprocess.Popen(command, cwd=DRIVOR, env=env, stdin=subprocess.DEVNULL,
                                     stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
            status['training_pid'] = child.pid
            save_json(status_path, status)
            returncode = child.wait()
            status['training_returncode'] = returncode
            save_json(status_path, status)
            assert returncode == 0, f'Training failed with exit code {returncode}; see training.log'
        log_text = (out / 'training.log').read_text()
        assert 'Num training samples: 85109' in log_text
        assert 'Num validation samples: 18179' in log_text
        checkpoint_dir = Path(cfg['output_dir']) / 'lightning_logs'
        checkpoints = list(checkpoint_dir.glob('version_*/checkpoints/last.ckpt'))
        assert len(checkpoints) == 1, checkpoints
        checkpoint = checkpoints[0]
        import torch
        payload = torch.load(checkpoint, map_location='cpu', weights_only=True, mmap=True)
        assert payload['epoch'] == 9, payload['epoch']
        assert payload['global_step'] == 13300, payload['global_step']
        metadata = {'checkpoint': str(checkpoint), 'epoch': payload['epoch'],
                    'global_step': payload['global_step'], 'tensor_count': len(payload['state_dict'])}
        del payload
        save_json(out / 'trained_checkpoint.json', metadata)
        status.update(stage='evaluating_epdms', **metadata)
        save_json(status_path, status)
        config_path = Path(cfg['output_dir']) / 'code/hydra/config.yaml'
        results = evaluate(out, checkpoint, config_path, args.eval_workers)
        status.update(success=True, results=results)
    except BaseException:
        status.update(success=False, error=traceback.format_exc())
        traceback.print_exc()
    finally:
        if child is not None and child.poll() is None:
            os.killpg(child.pid, signal.SIGTERM)
            try:
                child.wait(timeout=20)
            except subprocess.TimeoutExpired:
                os.killpg(child.pid, signal.SIGKILL)
                child.wait()
        status['stage'] = 'restoring_gpus'
        save_json(status_path, status)
        if owner.STATE.exists():
            try:
                owner.restore()
                status['gpu_placeholders_restored'] = True
            except BaseException:
                status.update(success=False, gpu_placeholders_restored=False,
                              restoration_error=traceback.format_exc())
        status.update(stage='complete' if status.get('success') else 'failed',
                      finished=True, finished_at=time.time())
        save_json(status_path, status)
        if status.get('success'):
            scores = status['results']
            (out / 'RESULTS.md').write_text(
                '# A28 — official DrivoR NAVSIM-v2 training recipe\n\n'
                '| Checkpoint | navtest EPDMS | navhard EPDMS |\n'
                '| --- | ---: | ---: |\n'
                f'| A28 Nav2, 10 epochs | {scores["navtest"]["epdms"]:.4f} | {scores["navhard"]["epdms"]:.4f} |\n\n'
                'Fresh generic ActionDiT/DINOv3 initialization; 85,109 training scenes; independent 18,179-scene validation; '
                'six PDMS supervision heads; effective batch 64; AdamW 0.0002; seed 2. '
                'A28 architecture and trajectory/future-register objectives retained. '
                'Final epoch 10 checkpoint evaluated with fresh end-to-end FP32 predictions on unmodified official NAVSIM main.\n\n'
                'Proposal-ranking coefficients NC/DAC/DDC/TTC/EP/Comfort: 10/13/6/14/15/2. '
                'navtest has all 12,146 valid unique scenes; navhard has all 5,912 valid unique scenes. '
                'Original eight GPU placeholder commands restored.\n')
        print(json.dumps(status, ensure_ascii=False), flush=True)
    raise SystemExit(0 if status.get('success') else 1)


if __name__ == '__main__':
    main()
