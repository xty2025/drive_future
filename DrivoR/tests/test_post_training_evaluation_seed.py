"""Automatic navtest pins seed2 independently of training options and YAML defaults."""
import json
import os
from pathlib import Path
import subprocess
import sys

import pytest


ROOT = Path(__file__).resolve().parents[1]
PIPELINES = [
    ('run_drivor_action_dit_dinov3_vitl_aux_train_eval.sh', ['human_diverse8_l1']),
    ('run_drivor_action_dit_dinov3_vitl_register_train_eval.sh', ['register_scorer']),
    ('run_drivor_diverse8_register_train_eval.sh', ['action_dit_human_xl1_diverse8_l1_register_scorer']),
    ('run_drivor_query_register_train_eval.sh', ['single_gt']),
    ('run_drivor_query_gt_train_eval.sh', ['human_diverse8_l1']),
    ('run_drivor_world_train_eval.sh', ['vjepa2_1_vitl']),
    ('run_drivor_pseudo_expert_train_eval.sh', []),
    ('run_drivor_half_ablation_train_eval.sh', ['a28']),
    ('run_drivor_half_ablation_train_eval.sh', ['method17_baseline']),
    ('run_drivor_half_ablation_train_eval.sh', ['method17_vae_patch4']),
    ('run_drivor_method17_full_train_eval.sh', ['navtrain']),
    ('run_drivor_method17_full_train_eval.sh', ['trainval']),
    ('run_drivor_navtrain_random_pe_train_eval.sh', ['register']),
    ('run_drivor_navtrain_random_pe_train_eval.sh', ['dino_patch4']),
    ('run_drivor_navtrain_random_pe_train_eval.sh', ['vae_patch4']),
    ('run_drivor_navtrain_random_pe_train_eval.sh', ['human_only']),
    ('run_drivor_navtrain_random_pe_train_eval.sh', ['human_diverse8']),
    ('run_drivor_navtrain_a28_learned_pe_no_rope_train_eval.sh', []),
    ('run_drivor_navtrain_patch_teacher_train_eval.sh', ['dinov2_ema']),
    ('run_drivor_navtrain_patch_teacher_train_eval.sh', ['dinov2_frozen']),
    ('run_drivor_navtrain_patch_teacher_train_eval.sh', ['sam3_frozen']),
    ('run_drivor_navtrain_patch_teacher_train_eval.sh', ['sam1_frozen']),
    ('run_drivor_navtrain_patch_teacher_train_eval.sh', ['vjepa2_frozen']),
    ('run_drivor_navtrain_patch_teacher_train_eval.sh', ['vjepa21_frozen']),
    ('run_drivor_navtrain_patch_teacher_train_eval.sh', ['dinov3_frozen']),
    ('run_drivor_gapfill_train_eval.sh', ['1']),
    ('run_drivor_gapfill_train_eval.sh', ['2']),
    ('run_drivor_gapfill_train_eval.sh', ['4']),
    ('run_drivor_gapfill_train_eval.sh', ['5']),
    ('run_drivor_gapfill_train_eval.sh', ['half_a28']),
    ('run_drivor_gapfill_train_eval.sh', ['original_random_no_register']),
    ('run_drivor_gapfill_train_eval.sh', ['original_random_register_aux']),
]


def clean_environment():
    return {key: value for key, value in os.environ.items()
            if not key.startswith(('DRIVOR_', 'TORCHELASTIC_'))
            and key not in ('RANK', 'NODE_RANK', 'LOCAL_RANK', 'WORLD_SIZE',
                            'SLURM_NODEID', 'PAI_JOB_ID', 'BASH_ENV', 'ENV')}


@pytest.mark.parametrize('script,arguments', PIPELINES)
def test_automatic_test_seed_is_two_even_when_training_seed_changes(tmp_path, script, arguments):
    # Run the actual orchestration scripts. Only their training and evaluation
    # subprocesses are replaced, so no model, dataset or DLC task is started.
    recorder = tmp_path / 'record.py'
    recorder.write_text(
        'import json, os, sys\n'
        'with open(os.environ["POSTTRAIN_TEST_EVENTS"], "a") as stream:\n'
        '    stream.write(json.dumps({"kind": sys.argv[1], "args": sys.argv[2:]}) + "\\n")\n'
    )
    checkpoint_python = tmp_path / 'checkpoint_python'
    checkpoint_python.write_text(
        f'#!{sys.executable}\n'
        'from pathlib import Path\nimport sys\n'
        'assert sys.argv[1].endswith("prepare_half_eval_checkpoint.py")\n'
        'run = Path(sys.argv[sys.argv.index("--run-dir") + 1])\n'
        'print(next(run.glob("lightning_logs/version_*/checkpoints/last.ckpt")))\n'
    )
    checkpoint_python.chmod(0o755)
    env = clean_environment()
    env.update(
        POSTTRAIN_TEST_PYTHON=sys.executable,
        POSTTRAIN_TEST_RECORDER=str(recorder),
        POSTTRAIN_TEST_EVENTS=str(tmp_path / 'events.jsonl'),
        DRIVOR_PYTHON=str(checkpoint_python),
        DRIVOR_RUN_ID='posttrain_seed_test',
        NAVSIM_EXP_ROOT=str(tmp_path / 'exp'),
        DRIVOR_HALF_ABLATION_ROOT=str(tmp_path / 'exp'),
        DRIVOR_METHOD17_OUTPUT_ROOT=str(tmp_path / 'exp'),
        DRIVOR_NAVTRAIN_RANDOM_PE_OUTPUT_ROOT=str(tmp_path / 'exp'),
        DRIVOR_A28_PE_OUTPUT_ROOT=str(tmp_path / 'exp'),
        DRIVOR_NAVTRAIN_PATCH_TEACHER_OUTPUT_ROOT=str(tmp_path / 'exp'),
        DRIVOR_GAPFILL_OUTPUT_ROOT=str(tmp_path / 'exp'),
        RANK='0', NODE_RANK='0', WORLD_SIZE='8', GPU_NUM='8',
    )
    shell = r'''
set -euo pipefail
bash() {
    case "$1" in
        */scripts/training/*_training.sh)
            "$POSTTRAIN_TEST_PYTHON" "$POSTTRAIN_TEST_RECORDER" train "$@"
            local experiment="${DRIVOR_EXPERIMENT:-${DRIVOR_HALF_TRAIN_EXP:-${DRIVOR_METHOD17_TRAIN_EXP:-}}}"
            test -n "$experiment"
            local checkpoint_dir="$NAVSIM_EXP_ROOT/ke/$experiment/$DRIVOR_RUN_ID/lightning_logs/version_0/checkpoints"
            mkdir -p "$checkpoint_dir"
            touch "$checkpoint_dir/last.ckpt"
            ;;
        */scripts/evaluation/*_evaluation.sh)
            "$POSTTRAIN_TEST_PYTHON" "$POSTTRAIN_TEST_RECORDER" eval "$@"
            ;;
        *) command bash "$@" ;;
    esac
}
export -f bash
command bash "$@"
'''
    result = subprocess.run(
        ['bash', '-c', shell, 'posttrain-test', str(ROOT / 'scripts/training' / script),
         *arguments, 'seed=17'], env=env, capture_output=True, text=True, timeout=15,
    )
    assert result.returncode == 0, result.stderr
    events = [json.loads(line) for line in (tmp_path / 'events.jsonl').read_text().splitlines()]
    assert [event['kind'] for event in events] == ['train', 'eval']
    assert 'seed=17' in events[0]['args']
    # Pin after all forwarded overrides, rather than inheriting the training seed.
    assert events[1]['args'][-1] == 'seed=2'


def test_every_direct_training_to_evaluation_family_is_exercised():
    families = {path.name for path in (ROOT / 'scripts/training').glob('*_train_eval.sh')
                if '/scripts/evaluation/' in path.read_text()}
    assert families == {script for script, _ in PIPELINES}


@pytest.mark.parametrize('override,expected', [([], '2'), (['seed=7'], '7')])
def test_shared_evaluation_launcher_explicitly_defaults_to_seed_two(tmp_path, override, expected):
    # Capture the final Python argv via the real launcher's config-query path.
    fake_python = tmp_path / 'python'
    fake_python.write_text(
        f'#!{sys.executable}\n'
        'import json, os, sys\nfrom pathlib import Path\n'
        'Path(os.environ["POSTTRAIN_TEST_CAPTURE"]).write_text(json.dumps(sys.argv[1:]))\n'
    )
    fake_python.chmod(0o755)
    data = tmp_path / 'data'
    metrics = tmp_path / 'metrics'
    for path in [data / 'navsim_logs/test', data / 'sensor_blobs/test', metrics / 'metadata']:
        path.mkdir(parents=True)
    checkpoint = tmp_path / 'model.ckpt'
    checkpoint.touch()
    env = clean_environment()
    env.update(DRIVOR_PYTHON=str(fake_python), OPENSCENE_DATA_ROOT=str(data),
               NAVSIM_TEST_METRIC_CACHE_PATH=str(metrics), NAVSIM_EXP_ROOT=str(tmp_path / 'exp'),
               POSTTRAIN_TEST_CAPTURE=str(tmp_path / 'argv.json'),
               DRIVOR_SCORE_WORKERS='1', CUDA_VISIBLE_DEVICES='0', PL_GLOBAL_SEED='17')
    result = subprocess.run(
        ['bash', str(ROOT / 'scripts/evaluation/run_drivor_pdm_score_evaluation.sh'),
         str(checkpoint), '--cfg', 'job', *override],
        env=env, capture_output=True, text=True, timeout=15,
    )
    assert result.returncode == 0, result.stderr
    argv = json.loads((tmp_path / 'argv.json').read_text())
    assert any(arg.endswith('/run_pdm_score_multi_gpu.py') for arg in argv)
    assert 'seed=2' in argv
    effective = dict(arg.split('=', 1) for arg in argv if '=' in arg)
    assert effective['seed'] == expected
