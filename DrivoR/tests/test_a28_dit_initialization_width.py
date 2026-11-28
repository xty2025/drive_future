"""Keep full A28 initialization/width comparisons matched through both launchers."""
import json
from pathlib import Path
import subprocess
import sys

from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf
import pytest

from test_post_training_evaluation_seed import clean_environment

ROOT = Path(__file__).resolve().parents[1]
WEIGHTS1024 = '/cpfs29jb/data/zhaozc/project/FastWam_re/checkpoints/ActionDiT_linear_interp_Wan22_alphascale_1024hdim_3outdim.pt'
VARIANTS = ('a28_no_dit_pretrain', 'a28_dit1024_pretrained')


def configuration(variant):
    with initialize_config_dir(version_base=None, config_dir=str(ROOT / 'navsim/planning/script/config/training')):
        return compose(config_name='gapfill_' + variant, overrides=[
            'train_test_split/scene_filter=all_scenes', 'train_test_split_synthetic/scene_filter=all_scenes'])


@pytest.mark.parametrize('variant', VARIANTS)
def test_agent_changes_only_the_requested_initialization_or_checkpoint_geometry(variant):
    cfg, baseline = configuration(variant), configuration('a28_repeat')
    if variant == 'a28_no_dit_pretrain':
        baseline.agent.config.action_dit.pretrained_path = None
    else:
        baseline.agent.config.action_dit.update(dict(hidden_dim=1024, ffn_dim=4096, pretrained_path=WEIGHTS1024))
    assert OmegaConf.to_container(cfg.agent, resolve=False) == OmegaConf.to_container(baseline.agent, resolve=False)
    assert cfg.runtime == baseline.runtime and cfg.trainer == baseline.trainer and cfg.dataloader == baseline.dataloader
    assert cfg.runtime.training_data_scope == 'navtrain' and cfg.agent.scheduler_args.dataset_size == 85109
    assert cfg.trainer.params.max_epochs == 25 and cfg.agent.num_gpus == 64
    assert cfg.seed == 2 and not cfg.auto_resume and cfg.train_ckpt_path is None


@pytest.mark.parametrize('variant', VARIANTS)
def test_train_and_eval_launchers_keep_the_correct_initialization_and_full_scope(tmp_path, variant):
    fake = tmp_path / 'python'
    fake.write_text(f'#!{sys.executable}\nimport json,sys\nprint(json.dumps(sys.argv[1:]))\n')
    fake.chmod(0o755)
    env = clean_environment()
    env.update(DRIVOR_PYTHON=str(fake), DRIVOR_GAPFILL_OUTPUT_ROOT=str(tmp_path / 'exp'))
    launcher = ROOT / ('scripts/training/run_drivor_' + variant + '_train_eval.sh')
    result = subprocess.run(['bash', str(launcher), 'agent.config.action_dit.pretrained_path=/wrong',
        'train_test_split=navtrain_half', '--cfg', 'job', '--package', 'agent'],
        env=env, text=True, capture_output=True, timeout=15)
    assert result.returncode == 0, result.stderr
    args = json.loads(result.stdout)
    values = dict((k.lstrip('+'), v) for arg in args if '=' in arg for k, v in [arg.split('=', 1)])
    assert '--config-name=gapfill_' + variant in args
    assert values['agent'] == 'drivoR_gapfill_' + variant
    assert values['train_test_split'] == 'navtrain' and values['agent.scheduler_args.dataset_size'] == '85109'
    assert values['agent.config.action_dit.pretrained_path'] == ('null' if variant == 'a28_no_dit_pretrain' else WEIGHTS1024)
    assert values['trainer.params.strategy'] == 'ddp' and values['trainer.params.precision'] == 'bf16-mixed'
    data, metrics = tmp_path / 'data', tmp_path / 'metrics'
    for path in (data / 'navsim_logs/test', data / 'sensor_blobs/test', metrics / 'metadata'):
        path.mkdir(parents=True)
    checkpoint = tmp_path / 'last.ckpt'; checkpoint.touch()
    env.update(OPENSCENE_DATA_ROOT=str(data), NAVSIM_TEST_METRIC_CACHE_PATH=str(metrics), DRIVOR_SCORE_WORKERS='1')
    result = subprocess.run(['bash', str(ROOT / 'scripts/evaluation/run_drivor_gapfill_evaluation.sh'),
        variant, str(checkpoint), 'seed=17', 'trainer.params.precision=bf16-mixed',
        'agent.config.action_dit.pretrained_path=/wrong', '--cfg', 'job', '--package', 'agent'],
        env=env, text=True, capture_output=True, timeout=15)
    assert result.returncode == 0, result.stderr
    args = json.loads(result.stdout)
    values = dict((k.lstrip('+'), v.strip("'")) for arg in args if '=' in arg for k, v in [arg.split('=', 1)])
    assert values['agent'] == 'drivoR_gapfill_' + variant
    assert values['agent.config.action_dit.pretrained_path'] == 'null'
    assert values['trainer.params.precision'] == '32-true' and values['seed'] == '2'
