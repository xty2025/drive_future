"""Pretrained full-navtrain control must never inherit random initialization."""
import json
from pathlib import Path
import subprocess
import sys

from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf
import pytest

from test_post_training_evaluation_seed import clean_environment

ROOT = Path(__file__).resolve().parents[1]
PRETRAINED = '/cpfs29jb/data/zhaozc/project/FastWam_re/checkpoints/ActionDiT_linear_interp_Wan22_alphascale_256hdim_1024ffn_3outdim.pt'
NAME = 'navtrain_a28_learned_pe_no_rope'


def test_pretrained_control_differs_from_a31_only_in_dit_initialization():
    with initialize_config_dir(version_base=None, config_dir=str(ROOT / 'navsim/planning/script/config/training')):
        overrides = ['train_test_split/scene_filter=all_scenes', 'train_test_split_synthetic/scene_filter=all_scenes']
        control = compose(config_name=NAME, overrides=overrides)
        random = compose(config_name='navtrain_random_pe_register', overrides=overrides)
    assert control.agent.config.action_dit.pretrained_path == PRETRAINED
    assert control.agent.config.future_register.rope_mode == 'none'
    assert control.agent.config.future_register.action_pe == 'learned'
    assert control.agent.scheduler_args.dataset_size == 85109
    assert control.agent.config.future_register.target_kind == 'dinov3_registers'
    control.agent.config.action_dit.pretrained_path = None
    control.experiment_name = random.experiment_name
    assert OmegaConf.to_container(control, resolve=False) == OmegaConf.to_container(random, resolve=False)


@pytest.mark.parametrize('mode', ['training', 'train_eval'])
def test_training_launch_pins_full_data_and_the_original_pretrained_checkpoint(tmp_path, mode):
    fake = tmp_path / 'python'
    fake.write_text(f'#!{sys.executable}\nimport json,sys\nprint(json.dumps(sys.argv[1:]))\n')
    fake.chmod(0o755)
    env = clean_environment()
    env.update(DRIVOR_PYTHON=str(fake), DRIVOR_A28_PE_OUTPUT_ROOT=str(tmp_path / 'exp'),
               WORLD_SIZE='8', RANK='3', GPU_NUM='8', MASTER_ADDR='dlc-master-0')
    result = subprocess.run(['bash', str(ROOT / f'scripts/training/run_drivor_{NAME}_{mode}.sh'),
        'agent.config.action_dit.pretrained_path=null', 'train_test_split=navtrain_half',
        'agent.scheduler_args.dataset_size=42555', '--cfg', 'job', '--package', 'agent'],
        env=env, text=True, capture_output=True, timeout=15)
    assert result.returncode == 0, result.stderr
    args = json.loads(result.stdout)
    values = dict((k.lstrip('+'), v) for arg in args if '=' in arg for k, v in [arg.split('=', 1)])
    assert values['agent.config.action_dit.pretrained_path'] == PRETRAINED
    assert values['agent'] == 'drivoR_' + NAME
    assert values['train_test_split'] == 'navtrain' and values['agent.scheduler_args.dataset_size'] == '85109'
    assert '--config-name=' + NAME in args
    assert 'torch.distributed.run' not in args


def test_evaluation_restores_trained_checkpoint_and_pins_scene_seed2_fp32(tmp_path):
    fake = tmp_path / 'python'
    fake.write_text(f'#!{sys.executable}\nimport json,sys\nprint(json.dumps(sys.argv[1:]))\n')
    fake.chmod(0o755)
    data, metrics = tmp_path / 'data', tmp_path / 'metrics'
    for path in [data / 'navsim_logs/test', data / 'sensor_blobs/test', metrics / 'metadata']:
        path.mkdir(parents=True)
    checkpoint = tmp_path / 'last.ckpt'
    checkpoint.touch()
    env = clean_environment()
    env.update(DRIVOR_PYTHON=str(fake), DRIVOR_A28_PE_OUTPUT_ROOT=str(tmp_path / 'exp'),
               OPENSCENE_DATA_ROOT=str(data), NAVSIM_TEST_METRIC_CACHE_PATH=str(metrics), DRIVOR_SCORE_WORKERS='1')
    result = subprocess.run(['bash', str(ROOT / f'scripts/evaluation/run_drivor_{NAME}_evaluation.sh'),
        str(checkpoint), '--cfg', 'job', 'seed=17', 'trainer.params.precision=bf16-mixed',
        'agent.config.action_dit.pretrained_path=/wrong'], env=env, text=True, capture_output=True, timeout=15)
    assert result.returncode == 0, result.stderr
    values = dict((k.lstrip('+'), v.strip("'")) for arg in json.loads(result.stdout) if '=' in arg
                  for k, v in [arg.split('=', 1)])
    assert values['agent'] == 'drivoR_' + NAME
    assert values['agent.checkpoint_path'] == str(checkpoint)
    assert values['agent.config.action_dit.pretrained_path'] == 'null'
    assert values['seed'] == '2' and values['trainer.params.precision'] == '32-true'
