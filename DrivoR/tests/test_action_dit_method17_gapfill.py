"""Behavioral and launch-path checks for the original and added gap-filling runs."""
import json
from pathlib import Path
import subprocess
import sys

from hydra import compose, initialize_config_dir
from hydra.utils import get_class
from omegaconf import OmegaConf
import pytest
import torch

from navsim.agents.drivoR_action_dit import model as model_module
from navsim.agents.drivoR_action_dit.loss import DrivoRActionDiTLoss
from test_action_dit_register import TinyEncoder, oracle
from test_diverse8_register import compose as compose_agent, sample
from test_post_training_evaluation_seed import clean_environment

ROOT = Path(__file__).resolve().parents[1]
CASES = [('1','original_random_rope'), ('2','original_pretrained_rope'),
         ('4','method17_no_register'), ('5','method17_register_aux'), ('half_a28','half_a28'),
         ('original_random_no_register','original_random_no_register'),
         ('original_random_register_aux','original_random_register_aux'),
         *[(name,name) for name in ('original_pretrained_a23','original_pretrained_a27',
                                   'original_pretrained_a29','original_pretrained_a30','wan21_1p3b')]]
PRETRAINED = '/cpfs29jb/data/zhaozc/project/FastWam_re/checkpoints/ActionDiT_linear_interp_Wan22_alphascale_256hdim_1024ffn_3outdim.pt'
WAN21 = '/cpfs29jb/data/zhaozc/project/FastWam_re/checkpoints/Wan-AI/Wan2.1-T2V-1.3B'


def pretrained_path(variant):
    if variant == 'wan21_1p3b':
        return WAN21
    if variant.startswith('original_pretrained_') or variant == 'half_a28':
        return PRETRAINED
    return None


def training_config(variant):
    with initialize_config_dir(version_base=None, config_dir=str(ROOT/'navsim/planning/script/config/training')):
        return compose(config_name='gapfill_'+variant, overrides=[
            'train_test_split/scene_filter=all_scenes', 'train_test_split_synthetic/scene_filter=all_scenes'])


@pytest.mark.parametrize('number,variant', CASES)
def test_data_initialization_and_loss_recipe_are_selected_together(number, variant):
    cfg = training_config(variant)
    model, action, future = cfg.agent.config, cfg.agent.config.action_dit, cfg.agent.config.future_register
    half = variant == 'half_a28'
    large = variant.startswith('method17_')
    wan = variant == 'wan21_1p3b'
    assert cfg.runtime.training_data_scope == ('navtrain_half' if half else 'navtrain')
    assert cfg.agent.scheduler_args.dataset_size == (42555 if half else 85109)
    assert not cfg.runtime.validation_is_training_subset and cfg.runtime.scheduler_dataset_size_from_data
    assert cfg.trainer.params.max_epochs == 25
    assert cfg.trainer.params.precision == ('32-true' if wan else 'bf16-mixed')
    assert cfg.trainer.params.strategy == ('deepspeed_stage_2' if wan else 'ddp')
    assert cfg.agent.num_gpus == 64 and cfg.agent.lr_args.fused and cfg.runtime.validation_fp32
    assert cfg.seed == 2 and cfg.train_ckpt_path is None and not cfg.auto_resume
    assert (action.hidden_dim,action.num_layers,action.num_heads,action.attn_head_dim) == (
        (1536,30,12,128) if wan else ((1024,24,16,64) if large else (256,30,24,128)))
    assert action.pretrained_path == pretrained_path(variant)
    if wan:
        assert action.ffn_dim == 8960 and action.freq_dim == 256 and action.eps == 1e-6
        assert action.pretrained_format == 'wan21_native'
        assert action.forward_autocast_dtype == 'bf16' and action.ema_after_lightning_step
    assert not action.gradient_checkpointing and action.inference_kv_cache and action.num_inference_steps == 10
    assert model.pseudo_expert.enabled and model.pseudo_expert.source == 'diverse8'
    assert model.pseudo_expert.weight == .5 and model.pseudo_expert.loss_type == 'l1'
    assert not model.multi_gt.enabled and model.long_trajectory_additional_poses == 0
    assert future.human_loss_type == 'l1' and future.loss_type == 'velocity'
    assert future.enabled == (not variant.endswith('_no_register') and variant != 'original_pretrained_a23')
    assert future.scorer.enabled == (variant in ('original_random_rope','original_pretrained_rope','half_a28',
                                                'original_pretrained_a30','wan21_1p3b'))
    assert future.get('supervision_scope','human_and_diverse') == ('human_only' if variant in ('original_pretrained_a29','original_pretrained_a30') else 'human_and_diverse')
    if not large:
        assert future.rope_mode == 'continuous' and future.action_pe == 'none'
    else:
        assert future.rope_mode == 'separate'
    if variant.endswith('_no_register') or variant == 'original_pretrained_a23':
        assert action.rope_mode == 'continuous' and action.action_pe == 'none'


def test_pretrained_full_and_half_share_the_exact_agent_and_model():
    full, half = training_config('original_pretrained_rope'), training_config('half_a28')
    half.agent.scheduler_args.dataset_size = full.agent.scheduler_args.dataset_size
    assert OmegaConf.to_container(full.agent,resolve=False) == OmegaConf.to_container(half.agent,resolve=False)


def tiny_agent(monkeypatch, tmp_path, name):
    raw = compose_agent(name)
    cfg = raw.config
    cfg.tf_d_model = 8; cfg.tf_d_ffn = 16; cfg.proposal_num = 4
    cfg.scorer_ref_num = 1; cfg.refiner_num_heads = 2
    cfg.action_dit.update(dict(hidden_dim=8,ffn_dim=16,freq_dim=8,num_heads=2,
        attn_head_dim=4,num_layers=2,num_inference_steps=2,pretrained_path=None))
    cfg.pseudo_expert.path = str(tmp_path)
    cfg.pseudo_expert.fallback_paths = []
    for key in ['frames_root','rollouts_root','sensor_blobs_path']:
        cfg.future_register[key] = str(tmp_path)
    monkeypatch.setattr(model_module,'DinoV3ImageEncoder',TinyEncoder)
    value = get_class(raw._target_)(cfg,lr_args=dict(name='AdamW',base_lr=.001,base_batch_size=1),
                                   loss=DrivoRActionDiTLoss())
    value.compute_score = oracle
    return value.eval()


def extra_targets(targets):
    return dict(targets,pseudo_expert_fallback=torch.tensor([False]),
                diverse_gt_like_mask=torch.zeros_like(targets['pseudo_expert_mask']))


@pytest.mark.parametrize('name', ['drivoR_gapfill_method17_no_register',
                                 'drivoR_gapfill_original_random_no_register'])
def test_without_register_needs_no_future_images_but_still_uses_diverse8(monkeypatch,tmp_path,sample,name):
    agent = tiny_agent(monkeypatch,tmp_path,name)
    model = agent._drivor_model
    # Auxiliary GT losses are intentionally gated by the agent's training
    # state. Disable only model dropout to compare identical predictions.
    agent.train()
    model.eval()
    assert not hasattr(model,'ema_teacher') and not hasattr(model.action_dit,'register_encoder')
    assert not hasattr(model,'register_score_projection') and not hasattr(model,'score_fusion')
    assert len(agent.get_target_builders()) == 2
    features, targets = sample
    targets = {k:v for k,v in extra_targets(targets).items() if 'future_register' not in k}
    torch.manual_seed(7)
    output = agent.forward_train(features,targets)
    losses = agent.compute_loss(features,targets,output)
    assert 'predicted_registers' not in output and 'future_register_loss' not in losses
    no_diverse = dict(targets,pseudo_expert_mask=torch.zeros_like(targets['pseudo_expert_mask']))
    torch.manual_seed(7)
    without = agent.forward_train(features,no_diverse)
    without_losses = agent.compute_loss(features,no_diverse,without)
    torch.testing.assert_close(output['proposals'],without['proposals'],rtol=0,atol=0)
    assert losses['trajectory_loss'] > without_losses['trajectory_loss']
    losses['loss'].backward()
    assert model.action_dit.blocks[0].self_attn.q.weight.grad.abs().sum() > 0


@pytest.mark.parametrize('name', ['drivoR_gapfill_method17_register_aux',
                                 'drivoR_gapfill_original_random_register_aux'])
def test_auxiliary_register_is_trained_but_cannot_change_scorer_input(monkeypatch,tmp_path,sample,name):
    agent = tiny_agent(monkeypatch,tmp_path,name)
    model = agent._drivor_model
    features,targets = sample
    output = agent.forward_train(features,extra_targets(targets))
    losses = agent.compute_loss(features,extra_targets(targets),output)
    assert output['predicted_registers'].shape == (1,4,8,4,16)
    assert losses['future_register_loss'].isfinite() and losses['future_register_loss'] > 0
    assert not model.use_register_scorer
    assert not hasattr(model,'register_score_projection') and not hasattr(model,'score_fusion')
    losses['future_register_loss'].backward()
    assert model.action_dit.register_head.weight.grad.abs().sum() > 0
    assert model.action_dit.future_time_embedding.grad.abs().sum() > 0
    assert all(parameter.grad is None for parameter in model.ema_teacher.parameters())
    scene,ego = model.encode_scene(features)
    predicted = output['predicted_registers'].detach().requires_grad_()
    score = model.score_proposals(output['proposals'],scene,ego,predicted)['pdm_score']
    changed = model.score_proposals(output['proposals'],scene,ego,predicted+100)['pdm_score']
    torch.testing.assert_close(score,changed,rtol=0,atol=0)
    assert torch.autograd.grad(score.sum(),predicted,allow_unused=True)[0] is None
    monkeypatch.setattr(model.ema_teacher,'forward',lambda *args: pytest.fail('Inference read future GT'))
    with torch.no_grad():
        assert agent(features)['trajectory'].shape == (1,8,3)


def test_l_ablations_keep_shared_initial_weights_of_the_current_baseline(monkeypatch,tmp_path):
    torch.manual_seed(2)
    baseline = tiny_agent(monkeypatch,tmp_path,'drivoR_method17').state_dict()
    for name in ['drivoR_gapfill_method17_no_register','drivoR_gapfill_method17_register_aux']:
        torch.manual_seed(2)
        variant = tiny_agent(monkeypatch,tmp_path,name).state_dict()
        common = baseline.keys() & variant.keys()
        assert any('action_dit.blocks.0.self_attn.q.weight' in key for key in common)
        for key in common:
            torch.testing.assert_close(baseline[key],variant[key],rtol=0,atol=0,msg=key)


def test_original_random_controls_preserve_shared_initialization_and_auxiliary_recipe(monkeypatch,tmp_path):
    baseline_config = training_config('original_random_rope')
    aux_config = training_config('original_random_register_aux')
    aux_config.agent.config.future_register.scorer.enabled = True
    assert OmegaConf.to_container(baseline_config.agent,resolve=False) == OmegaConf.to_container(aux_config.agent,resolve=False)
    torch.manual_seed(2)
    baseline = tiny_agent(monkeypatch,tmp_path,'drivoR_gapfill_original_random_rope').state_dict()
    for name in ['drivoR_gapfill_original_random_no_register','drivoR_gapfill_original_random_register_aux']:
        torch.manual_seed(2)
        variant = tiny_agent(monkeypatch,tmp_path,name).state_dict()
        common = baseline.keys() & variant.keys()
        assert any('action_dit.blocks.0.self_attn.q.weight' in key for key in common)
        assert any('scorer' in key for key in common)
        for key in common:
            torch.testing.assert_close(baseline[key],variant[key],rtol=0,atol=0,msg=key)


@pytest.mark.parametrize('number,variant', CASES)
def test_launcher_keeps_the_correct_split_and_initialization(tmp_path,number,variant):
    fake = tmp_path/'python'
    fake.write_text(f'#!{sys.executable}\nimport json,sys\nprint(json.dumps(sys.argv[1:]))\n')
    fake.chmod(0o755)
    env = clean_environment()
    env.update(DRIVOR_PYTHON=str(fake),DRIVOR_GAPFILL_OUTPUT_ROOT=str(tmp_path/'exp'),
               WORLD_SIZE='8',RANK='3',GPU_NUM='8',MASTER_ADDR='dlc-master-0')
    result = subprocess.run(['bash',str(ROOT/'scripts/training/run_drivor_gapfill_train_eval.sh'),number,
        'train_test_split=trainval','agent.scheduler_args.dataset_size=7',
        'agent.config.action_dit.pretrained_path=/wrong','runtime.validation_is_training_subset=true',
        '--cfg','job','--package','agent'],env=env,text=True,capture_output=True,timeout=15)
    assert result.returncode == 0,result.stderr
    args = json.loads(result.stdout)
    values = dict((k.lstrip('+'),v) for arg in args if '=' in arg for k,v in [arg.split('=',1)])
    assert '--config-name=gapfill_'+variant in args
    assert values['train_test_split'] == ('navtrain_half' if variant=='half_a28' else 'navtrain')
    assert values['agent.scheduler_args.dataset_size'] == ('42555' if variant=='half_a28' else '85109')
    assert values['agent.config.action_dit.pretrained_path'] == (pretrained_path(variant) or 'null')
    assert values['trainer.params.strategy'] == ('deepspeed_stage_2' if variant == 'wan21_1p3b' else 'ddp')
    assert values['trainer.params.precision'] == ('32-true' if variant == 'wan21_1p3b' else 'bf16-mixed')
    assert values['runtime.validation_is_training_subset'] == 'false'


@pytest.mark.parametrize('number,variant', CASES)
def test_evaluation_uses_the_same_architecture_and_always_seed2_fp32(tmp_path,number,variant):
    fake = tmp_path/'python'
    fake.write_text(f'#!{sys.executable}\nimport json,sys\nprint(json.dumps(sys.argv[1:]))\n')
    fake.chmod(0o755)
    data,metrics = tmp_path/'data',tmp_path/'metrics'
    for path in [data/'navsim_logs/test',data/'sensor_blobs/test',metrics/'metadata']:
        path.mkdir(parents=True)
    checkpoint=tmp_path/'last.ckpt';checkpoint.touch()
    env=clean_environment()
    env.update(DRIVOR_PYTHON=str(fake),DRIVOR_GAPFILL_OUTPUT_ROOT=str(tmp_path/'exp'),
               OPENSCENE_DATA_ROOT=str(data),NAVSIM_TEST_METRIC_CACHE_PATH=str(metrics),DRIVOR_SCORE_WORKERS='1')
    result=subprocess.run(['bash',str(ROOT/'scripts/evaluation/run_drivor_gapfill_evaluation.sh'),number,
        str(checkpoint),'seed=17','trainer.params.precision=bf16-mixed','--cfg','job','--package','agent'],
        env=env,text=True,capture_output=True,timeout=15)
    assert result.returncode==0,result.stderr
    args=json.loads(result.stdout)
    values=dict((k.lstrip('+'),v.strip("'")) for arg in args if '=' in arg for k,v in [arg.split('=',1)])
    expected='original_pretrained_rope' if variant=='half_a28' else variant
    assert values['agent']=='drivoR_gapfill_'+expected
    assert values['agent.checkpoint_path']==str(checkpoint)
    assert values['agent.config.action_dit.pretrained_path']=='null'
    assert values['seed']=='2' and values['trainer.params.precision']=='32-true'
