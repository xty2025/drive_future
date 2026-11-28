"""Wan2.1 paired experiments: exact repeat, VAE routing and frozen interfaces."""
from copy import deepcopy
from pathlib import Path
import json
import subprocess
import sys

from hydra import compose, initialize_config_dir
from hydra.utils import instantiate
from omegaconf import OmegaConf
import pytest
import torch
from torch import nn
from torch.nn import functional as F

from navsim.agents.drivoR_action_dit_register import vae_teacher
from navsim.agents.drivoR_action_dit import vae_image_encoder
from navsim.agents.drivoR_action_dit.vae_image_encoder import WanVaeImageEncoder
from test_action_dit_register import oracle
from test_diverse8_register import sample
from test_navtrain_random_pe import auxiliary_fields
from test_post_training_evaluation_seed import clean_environment
from test_a28_vae_both_frozen import normalized

ROOT = Path(__file__).resolve().parents[1]
REPEAT = 'wan21_1p3b_repeat'
DUAL = 'a28_wan21_1p3b_vae_both_frozen_patch4'
WEIGHTS = '/cpfs29jb/data/zhaozc/project/FastWam_re/checkpoints/Wan-AI/Wan2.1-T2V-1.3B'


def configuration(variant):
    with initialize_config_dir(version_base=None, config_dir=str(ROOT/'navsim/planning/script/config/training')):
        return compose(config_name='gapfill_'+variant, overrides=[
            'train_test_split/scene_filter=all_scenes', 'train_test_split_synthetic/scene_filter=all_scenes'])


def test_repeat_preserves_the_native_wan21_training_recipe():
    actual, baseline = configuration(REPEAT), configuration('wan21_1p3b')
    assert actual.agent == baseline.agent and actual.runtime == baseline.runtime
    assert actual.trainer == baseline.trainer and actual.dataloader == baseline.dataloader
    assert actual.seed == baseline.seed == 2
    assert actual.agent.lr_args.base_lr == 2e-4
    assert actual.trainer.params.gradient_clip_val == 0.0
    assert actual.trainer.params.strategy == 'deepspeed_stage_2'


def test_dual_replaces_only_visual_encoders_and_future_readout():
    actual, baseline = configuration(DUAL), configuration('wan21_1p3b')
    got = OmegaConf.to_container(actual.agent.config, resolve=False)
    expected = OmegaConf.to_container(baseline.agent.config, resolve=False)
    expected['image_backbone'] = deepcopy(got['image_backbone'])
    for key in ('target_kind', 'teacher_mode', 'pooling_grid', 'vae'):
        expected['future_register'][key] = deepcopy(got['future_register'][key])
    assert got == expected
    assert actual.runtime == baseline.runtime and actual.trainer == baseline.trainer
    cfg = actual.agent.config
    assert cfg.action_dit.pretrained_format == 'wan21_native'
    assert cfg.action_dit.pretrained_path == WEIGHTS
    assert (cfg.action_dit.hidden_dim, cfg.action_dit.ffn_dim, cfg.action_dit.num_layers,
            cfg.action_dit.num_heads, cfg.action_dit.attn_head_dim) == (1536, 8960, 30, 12, 128)
    assert dict(cfg.image_backbone.vae) == dict(cfg.future_register.vae)
    assert cfg.image_backbone.vae.version == 'wan21'
    assert not cfg.image_backbone.use_lora and not cfg.image_backbone.finetune
    assert cfg.future_register.teacher_mode == 'frozen' and list(cfg.future_register.pooling_grid) == [2, 2]
    assert list(cfg.image_size) == [1152, 672] and list(cfg.future_register.image_size) == [384, 384]
    assert 'current_patch_pool_grid' not in cfg.image_backbone
    assert cfg.proposal_num == 64 and cfg.pseudo_expert.weight == .5
    assert actual.agent.scheduler_args.dataset_size == 85109 and actual.trainer.params.max_epochs == 25


@pytest.mark.parametrize('version,width,factor,filename', [
    ('wan21', 16, 8, 'Wan2.1_VAE.pth'), ('wan22', 48, 16, 'Wan2.2_VAE.pth')])
def test_loader_selects_matching_architecture_and_checkpoint(tmp_path, version, width, factor, filename):
    source = tmp_path/'vae.py'
    source.write_text('''import torch
from torch import nn
class WanVideoVAE(nn.Module):
    z_dim=16
    upsampling_factor=8
    def __init__(self):
        super().__init__(); self.model=nn.Linear(1,self.z_dim,bias=False)
class WanVideoVAE38(WanVideoVAE):
    z_dim=48
    upsampling_factor=16
''')
    torch.save({'weight': torch.full((width, 1), .75)}, tmp_path/filename)
    options = OmegaConf.create(dict(source_file=str(source), checkpoint_path=str(tmp_path), version=version))
    actual = vae_teacher.load_wan_vae(options)
    assert actual.z_dim == width and actual.upsampling_factor == factor
    assert not actual.training and not any(p.requires_grad for p in actual.parameters())
    torch.testing.assert_close(actual.model.weight, torch.full((width, 1), .75))
    if version == 'wan22':
        del options.version
        default = vae_teacher.load_wan_vae(options)
        torch.testing.assert_close(default.model.weight, actual.model.weight)


def test_loader_rejects_an_unknown_version():
    with pytest.raises(ValueError, match='Unsupported Wan VAE version'):
        vae_teacher.load_wan_vae(OmegaConf.create(dict(version='unknown')))


class TinyWan21(nn.Module):
    z_dim = 16
    upsampling_factor = 8
    def __init__(self):
        super().__init__()
        self.projection = nn.Conv3d(3, 16, 1, bias=False)
        self.requires_grad_(False)
    def single_encode(self, video, device):
        assert video.shape[2] == 1
        return F.avg_pool3d(self.projection(video), (1, 8, 8))


@pytest.fixture
def fake_vaes(monkeypatch):
    def load(options):
        assert options.version == 'wan21'
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(123)
            return TinyWan21().eval()
    monkeypatch.setattr(vae_teacher, 'load_wan_vae', load)
    monkeypatch.setattr(vae_image_encoder, 'load_wan_vae', load)


def test_native_current_grid_matches_future_pixels_without_time_pooling(fake_vaes):
    options = configuration(DUAL).agent.config.image_backbone
    options.use_grid_mask = False
    current = WanVaeImageEncoder(options, [32, 32], 16, 1, 0).eval()
    with torch.no_grad():
        current.neck.weight.copy_(torch.eye(16)); current.neck.bias.zero_()
    future = vae_teacher.WanVaeTargets(options.vae, pooling_grid=[2, 2], chunk_size=3)
    pixels = torch.randint(256, (1, 1, 8, 3, 32, 32), dtype=torch.uint8)
    targets = future(pixels, torch.ones(1, 1, 8, dtype=torch.bool))
    current_tokens = current(normalized(pixels[:, :, 0])).reshape(1, 4, 4, 16)
    pooled = F.adaptive_avg_pool2d(current_tokens.permute(0, 3, 1, 2), (2, 2)).flatten(2).transpose(1, 2)
    torch.testing.assert_close(pooled, targets[:, 0, 0], atol=2e-7, rtol=1e-5)
    assert targets.shape == (1, 1, 8, 4, 16)
    changed = pixels.clone(); changed[:, :, 3] = 0
    altered = future(changed, torch.ones(1, 1, 8, dtype=torch.bool))
    for frame in range(8):
        if frame != 3:
            torch.testing.assert_close(targets[:, :, frame], altered[:, :, frame], rtol=0, atol=0)
    assert not torch.equal(targets[:, :, 3], altered[:, :, 3])


def test_training_updates_neck_and_dit_but_both_vaes_stay_frozen(fake_vaes, tmp_path, sample):
    raw = configuration(DUAL).agent
    cfg = raw.config
    cfg.image_size = [32, 32]; cfg.image_backbone.use_grid_mask = False
    cfg.tf_d_model = 8; cfg.tf_d_ffn = 16; cfg.scorer_ref_num = 1; cfg.refiner_num_heads = 2
    cfg.action_dit.update(dict(hidden_dim=8, ffn_dim=16, freq_dim=8, num_heads=2,
        attn_head_dim=4, num_layers=2, num_inference_steps=2, pretrained_path=None))
    cfg.future_register.image_size = [32, 32]; cfg.future_register.teacher_batch_size = 4
    cfg.pseudo_expert.path = str(tmp_path); cfg.pseudo_expert.fallback_paths = []
    cfg.future_register.frames_root = str(tmp_path); cfg.future_register.rollouts_root = str(tmp_path)
    cfg.future_register.sensor_blobs_path = str(tmp_path)
    raw.lr_args = dict(name='AdamW', base_lr=.001, base_batch_size=1)
    raw.scheduler_args = None; raw.score_worker = None
    agent = instantiate(raw).train(); agent.compute_score = oracle
    model = agent._drivor_model
    model.scorer_attention.eval()
    features, targets = sample
    features = dict(features, image=normalized(torch.randint(256, (1, 1, 3, 32, 32), dtype=torch.uint8)))
    targets = auxiliary_fields(targets)
    frozen = list(model.image_backbone.encoder.parameters()) + list(model.ema_teacher.parameters())
    before = [p.detach().clone() for p in frozen]
    optimizer = agent.get_optimizers()[0]
    owned = {id(p) for group in optimizer.param_groups for p in group['params']}
    assert not any(id(p) in owned or p.requires_grad for p in frozen)
    assert model.image_backbone(features['image']).shape == (1, 16, 8)
    prediction = agent.forward_train(features, targets)
    assert prediction['proposals'].shape == (1, 64, 8, 3)
    assert prediction['predicted_registers'].shape == (1, 64, 8, 4, 16)
    loss = agent.compute_loss(features, targets, prediction)['loss']
    assert torch.isfinite(loss)
    loss.backward()
    assert model.image_backbone.neck.weight.grad.abs().sum() > 0
    assert model.action_dit.register_head.weight.grad.abs().sum() > 0
    optimizer.step(); model.ema_teacher.update(None)
    assert model.ema_teacher.updates == 0
    for parameter, previous in zip(frozen, before):
        assert parameter.grad is None
        torch.testing.assert_close(parameter, previous, rtol=0, atol=0)


@pytest.mark.parametrize('variant', (REPEAT, DUAL))
def test_launchers_select_native_wan_weights_and_zero2(tmp_path, variant):
    fake = tmp_path/'python'
    fake.write_text(f'#!{sys.executable}\nimport json,sys\nprint(json.dumps(sys.argv[1:]))\n')
    fake.chmod(0o755)
    env = clean_environment()
    env.update(DRIVOR_PYTHON=str(fake), DRIVOR_GAPFILL_OUTPUT_ROOT=str(tmp_path/'exp'))
    launcher = ROOT/('scripts/training/run_drivor_'+variant+'_train_eval.sh')
    result = subprocess.run(['bash', str(launcher), '--cfg', 'job'], env=env,
                            text=True, capture_output=True, timeout=15)
    assert result.returncode == 0, result.stderr
    args = json.loads(result.stdout)
    values = dict((key.lstrip('+'), value) for arg in args if '=' in arg for key, value in [arg.split('=', 1)])
    assert values['agent.config.action_dit.pretrained_path'] == WEIGHTS
    assert values['trainer.params.strategy'] == 'deepspeed_stage_2'
    assert values['trainer.params.precision'] == '32-true'
    assert values['train_test_split'] == 'navtrain'
    assert values['agent.scheduler_args.dataset_size'] == '85109'
