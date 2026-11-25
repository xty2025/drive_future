"""Shared DiT speed paths preserve predictions, training gradients and val diagnostics."""

from types import SimpleNamespace

import numpy as np
from omegaconf import OmegaConf
import pytest
import torch
from torch import nn

from navsim.agents.drivoR_action_dit.action_dit import ActionDiT
from navsim.agents.drivoR_action_dit.flow import ContinuousFlowSchedule
from navsim.agents.drivoR_action_dit.model import DrivoRActionDiTModel
from navsim.agents.drivoR_action_dit_register.dit import ActionRegisterDiT
from navsim.agents.drivoR_action_dit_register.model import DrivoRActionRegisterModel
from navsim.agents.drivoR_action_dit_register.mot import ActionRegisterMoT
from navsim.agents.drivoR_action_dit_register.agent import DrivoRActionRegisterAgent
from navsim.agents.drivoR_action_dit_register import targets as rgb_targets
from navsim.planning.script.run_training import validation_target_builders
from navsim.planning.training.dit_runtime import configure_dit_checkpointing


def generator(kind):
    dit = ActionDiT(hidden_dim=16, ffn_dim=32, freq_dim=8, num_heads=2,
                    attn_head_dim=8, num_layers=2, context_dim=8)
    if kind == 'action':
        return dit
    if kind == 'mot':
        video = OmegaConf.create(dict(hidden_dim=24, ffn_dim=48, freq_dim=8,
            num_heads=2, attn_head_dim=8, num_layers=2, eps=1e-6,
            gradient_checkpointing=True, pretrained_path=None))
        return ActionRegisterMoT(dit, video, 12, context_dim=8)
    options = dict(token_order='register_first' if kind=='first' else 'action_first',
                   rope_mode='none' if kind=='learned' else 'separate' if kind=='first' else 'continuous',
                   action_pe='learned' if kind=='learned' else 'none',
                   attention_mode='bidirectional' if kind=='bidirectional' else 'register_reads_action')
    return ActionRegisterDiT(dit,12,**options)


@pytest.mark.parametrize('kind',['action','joint','first','learned','bidirectional','mot'])
def test_kv_cache_projects_once_per_layer_and_keeps_every_output(kind):
    torch.manual_seed(4)
    model = generator(kind).eval()
    state_keys = tuple(model.state_dict())
    action = torch.randn(2,3,8,3)
    registers = torch.randn(2,3,32,12)
    scene = torch.randn(2,17,8)
    ego = torch.randn(2,8)
    counts = {}
    handles = []
    for name, module in model.named_modules():
        if name.endswith(('cross_attn.k','cross_attn.v')):
            counts[name] = 0
            def record(_module, _args, _output, key=name):
                counts[key] += 1
            handles.append(module.register_forward_hook(record))
    def call(time, context=None, current_scene=scene):
        args = (action,time,current_scene,ego) if kind=='action' else (action,registers,time,current_scene,ego)
        return model(*args,**({'inference_context':context} if context is not None else {}))
    with torch.no_grad():
        expected = [call(torch.full((2,3),t)) for t in (900.,500.,100.)]
        assert set(counts.values()) == {3}
        counts.update({key:0 for key in counts})
        context = model.prepare_inference_context(scene,ego)
        for time,reference in zip((900.,500.,100.),expected):
            actual = call(torch.full((2,3),time),context)
            for x,y in zip((actual,) if kind=='action' else actual,
                           (reference,) if kind=='action' else reference):
                torch.testing.assert_close(x,y,rtol=0,atol=0)
        assert set(counts.values()) == {1}
        other_scene = scene+2
        other_context = model.prepare_inference_context(other_scene,ego)
        a = call(torch.full((2,3),100.),other_context,other_scene)
        b = call(torch.full((2,3),100.),None,other_scene)
        for x,y in zip((a,) if kind=='action' else a,(b,) if kind=='action' else b):
            torch.testing.assert_close(x,y,rtol=0,atol=0)
    with pytest.raises(ValueError,match='no-grad'):
        call(torch.full((2,3),100.),context)
    assert tuple(model.state_dict()) == state_keys
    for handle in handles:
        handle.remove()


@pytest.mark.parametrize('kind',['action','joint','mot'])
def test_sampler_creates_fresh_context_and_training_still_backpropagates(kind):
    cls = DrivoRActionDiTModel if kind=='action' else DrivoRActionRegisterModel
    model = cls.__new__(cls)
    nn.Module.__init__(model)
    model.action_dit = generator(kind)
    model.proposal_num, model.poses_num = 3,8
    model.register_count, model.register_dim = 32,12
    model.num_inference_steps = 3
    model.schedule = ContinuousFlowSchedule()
    scene,ego = torch.randn(1,11,8),torch.randn(1,8)
    action,registers = torch.randn(1,3,8,3),torch.randn(1,3,32,12)
    def sample():
        return (model.sample_normalized(scene,ego,action) if kind=='action'
                else model.sample_joint(scene,ego,action,registers))
    with torch.no_grad():
        model.inference_kv_cache = False
        reference = sample()
        model.inference_kv_cache = True
        actual = sample()
        for x,y in zip((reference,) if kind=='action' else reference,(actual,) if kind=='action' else actual):
            torch.testing.assert_close(x,y,atol=0,rtol=0)
        scene = scene+3
        actual = sample()
        model.inference_kv_cache = False
        reference = sample()
        for x,y in zip((reference,) if kind=='action' else reference,(actual,) if kind=='action' else actual):
            torch.testing.assert_close(x,y,atol=0,rtol=0)
        model.inference_kv_cache = True
    scene.requires_grad_()
    actual = sample()  # grad-enabled calls never use the detached context cache.
    sum(x.square().mean() for x in ((actual,) if kind=='action' else actual)).backward()
    assert scene.grad.abs().sum() > 0


def test_checkpoint_override_reaches_both_mot_experts_without_changing_visual_policy():
    model = nn.Module()
    model.dit = generator('mot')
    model.visual = nn.Module()
    model.visual.gradient_checkpointing = True
    assert configure_dit_checkpointing(model,None) == []
    changed = configure_dit_checkpointing(model,False)
    assert set(changed) == {'dit','dit.mixtures.video','dit.mixtures.action'}
    assert not any(module.use_gradient_checkpointing for module in model.modules()
                   if hasattr(module,'use_gradient_checkpointing'))
    assert model.visual.gradient_checkpointing


def test_val_target_selection_skips_future_rgb_only_for_joint_planning():
    agent = DrivoRActionRegisterAgent.__new__(DrivoRActionRegisterAgent)
    nn.Module.__init__(agent)
    agent._config = OmegaConf.create(dict(future_register=dict(stage='joint')))
    full = [object(),object()]
    agent.get_target_builders = lambda:full
    builders = validation_target_builders(agent)
    assert len(builders)==1 and builders[0].__class__.__name__=='DrivoRTargetBuilder'
    agent._config.future_register.stage = 'future_only'
    assert validation_target_builders(agent) is full
    assert validation_target_builders(SimpleNamespace(get_target_builders=lambda:full)) is full


def test_human_rgb_disk_cache_is_lossless_and_keeps_frame_order(tmp_path,monkeypatch):
    rng = np.random.default_rng(3)
    source = {f'log/CAM_F0/{i}.jpg':rng.integers(0,256,(25,31,3),dtype=np.uint8) for i in range(12)}
    frames = [SimpleNamespace(cameras=SimpleNamespace(cam_f0=SimpleNamespace(
        image=None,image_path=f'log/CAM_F0/{i}.jpg'))) for i in range(12)]
    scene = SimpleNamespace(scene_metadata=SimpleNamespace(initial_token='test',num_history_frames=4),frames=frames)
    calls = []
    def load(_root,path):
        calls.append(path)
        return source[path]
    monkeypatch.setattr(rgb_targets,'load_camera_image',load)
    expected = rgb_targets._human_future_targets(scene,tmp_path/'data',(16,12))
    calls.clear()
    cache = rgb_targets.human_rgb_cache_root(dict(human_image_cache_root=str(tmp_path/'cache')),
                                            tmp_path/'data',(16,12))
    first = rgb_targets._human_future_targets(scene,tmp_path/'data',(16,12),cache)
    assert calls == [f'log/CAM_F0/{i}.jpg' for i in range(4,12)]
    calls.clear()
    again = rgb_targets._human_future_targets(scene,tmp_path/'data',(16,12),cache)
    assert not calls
    for key in expected:
        assert torch.equal(expected[key],first[key]) and torch.equal(expected[key],again[key])
    assert len(list(cache.rglob('*.npy')))==8 and not list(cache.rglob('*.tmp'))
    other_size = rgb_targets.human_rgb_cache_root(dict(human_image_cache_root=str(tmp_path/'cache')),
                                                 tmp_path/'data',(8,6))
    other_source = rgb_targets.human_rgb_cache_root(dict(human_image_cache_root=str(tmp_path/'cache')),
                                                   tmp_path/'other_data',(16,12))
    assert cache != other_size and cache != other_source


def test_validation_keeps_all_64_proposal_scores_and_diagnostics():
    from navsim.planning.training.agent_lightning_module import AgentLightningModule
    calls = []
    class Agent(nn.Module):
        def name(self):
            return 'DrivoRTiny64'
        def forward(self, features):
            candidates = torch.zeros(1,64,8,3)
            return dict(trajectory=candidates[:,0],proposals=candidates,
                        pdm_score=torch.arange(64.)[None])
        def compute_score(self, targets, proposals):
            count = proposals.shape[1]
            calls.append(count)
            scores = torch.full((1,count),.8)
            return scores.mean(),scores.max(),scores,torch.zeros(()),torch.ones(1,7)*.8
    module = AgentLightningModule(Agent())
    logs = {}
    module.log = lambda name,value,**kw:logs.update({name:value})
    module.validation_step(({'image':torch.zeros(1,1,3,8,8)},
                            {'token':['scene'],'trajectory':torch.zeros(1,8,3)}),0)
    assert calls == [1,64]
    assert module._validation_pdms['scene'] == pytest.approx(.8)
    assert {'val/best_score','val/mean_score','val/lost_score',
            'val/score_hit_rate','val/top_5_score_hit_rate'} <= logs.keys()
