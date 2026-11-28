"""A28 candidate counts, physical future times and paired D2/D4 supervision."""
from copy import deepcopy
from io import BytesIO
import json
from pathlib import Path
import subprocess
import sys
import zipfile

from hydra import compose, initialize_config_dir
from hydra.utils import get_class
import numpy as np
from omegaconf import OmegaConf
from PIL import Image
import pytest
import torch

from navsim.agents.drivoR_action_dit import model as base_module
from navsim.agents.drivoR_action_dit.action_dit import ActionDiT, apply_rope
from navsim.agents.drivoR_action_dit.loss import DrivoRActionDiTLoss
from navsim.agents.drivoR_action_dit_register.dit import ActionRegisterDiT
from navsim.agents.drivoR_action_dit_register.diverse_targets import DiverseFutureRegisterTargetBuilder
from navsim.agents.drivoR_action_dit_register.future_time_grid import future_frame_indices, select_future_inputs
from navsim.agents.drivoR_pseudo_expert.loss import multi_expert_coverage_loss
from test_action_dit_register import TinyEncoder, oracle
from test_diverse8_register import compose as agent_config, sample
from test_post_training_evaluation_seed import clean_environment
from test_register_rope_reset import reference_rotation

ROOT=Path(__file__).resolve().parents[1]
VARIANTS=('a28_proposals16','a28_proposals32','a28_proposals128','a28_future_4s1hz',
          'a28_future_2s2hz','a28_diverse2','a28_diverse4')
FRAMES={'a28_future_4s1hz':(1,3,5,7),'a28_future_2s2hz':(0,1,2,3)}


@pytest.mark.parametrize('variant',VARIANTS)
def test_config_changes_only_the_requested_a28_item(variant):
    expected=OmegaConf.to_container(agent_config('drivoR_gapfill_original_pretrained_rope').config,resolve=False)
    actual=OmegaConf.to_container(agent_config('drivoR_gapfill_'+variant).config,resolve=False)
    if 'proposals' in variant:
        expected['proposal_num']=int(variant.removeprefix('a28_proposals'))
    elif variant in FRAMES:
        expected['future_register']['frame_indices']=list(FRAMES[variant])
    else:
        expected['pseudo_expert']['supervision_top_k']=int(variant[-1])
    assert actual==expected
    with initialize_config_dir(version_base=None,config_dir=str(ROOT/'navsim/planning/script/config/training')):
        cfg=compose(config_name='gapfill_'+variant,overrides=[
            'train_test_split/scene_filter=all_scenes','train_test_split_synthetic/scene_filter=all_scenes'])
    assert cfg.runtime.training_data_scope=='navtrain' and not cfg.runtime.validation_is_training_subset
    assert cfg.agent.scheduler_args.dataset_size==85109 and cfg.seed==2
    assert cfg.trainer.params.max_epochs==25 and cfg.trainer.params.precision=='bf16-mixed'
    assert cfg.agent.num_gpus==64 and cfg.agent.config.num_poses==8
    assert cfg.agent.config.future_register.get('teacher_mode','ema')=='ema'
    assert cfg.agent.config.future_register.scorer.enabled


def tiny_agent(monkeypatch,variant):
    raw=agent_config('drivoR_gapfill_'+variant);cfg=raw.config
    cfg.tf_d_model=8;cfg.tf_d_ffn=16;cfg.scorer_ref_num=1;cfg.refiner_num_heads=2
    cfg.action_dit.update(dict(hidden_dim=8,ffn_dim=16,freq_dim=8,num_heads=2,
        attn_head_dim=4,num_layers=2,num_inference_steps=2,pretrained_path=None))
    monkeypatch.setattr(base_module,'DinoV3ImageEncoder',TinyEncoder)
    agent=get_class(raw._target_)(cfg,lr_args=dict(name='AdamW',base_lr=.001,base_batch_size=1),
                                loss=DrivoRActionDiTLoss()).eval()
    agent.compute_score=oracle
    return agent


def auxiliary(targets):
    return dict(targets,pseudo_expert_fallback=torch.tensor([False]),
                diverse_gt_like_mask=torch.zeros_like(targets['pseudo_expert_mask']))


@pytest.mark.parametrize('variant',VARIANTS[:5]+(
    'a28_proposals256','a28_proposals128_repeat','a28_proposals128_trainval'))
def test_training_noise_teacher_scorer_and_inference_use_the_requested_shapes(monkeypatch,sample,variant):
    agent=tiny_agent(monkeypatch,variant);model=agent._drivor_model
    features,targets=sample;targets=auxiliary(targets)
    frames=FRAMES.get(variant,tuple(range(8)));count=model.proposal_num
    captured={}
    model.ema_teacher.register_forward_hook(lambda module,args,value:captured.update(
        pixels=args[0],valid=args[1],target=value))
    model.action_dit.register_forward_pre_hook(lambda module,args:captured.update(
        noisy_action=args[0],noisy_register=args[1],times=args[2]))
    # Expose the exact clean anchor after scaling; teacher remains production code.
    monkeypatch.setattr(torch,'randn_like',lambda value,**kwargs:torch.zeros_like(value))
    output=agent.forward_train(features,targets)
    assert output['proposals'].shape==(1,count,8,3)
    assert output['predicted_registers'].shape==(1,count,len(frames),4,16)
    assert model.register_score_projection[0].in_features==len(frames)*4*16
    assert captured['pixels'].shape[2]==len(frames)
    torch.testing.assert_close(captured['pixels'][:,0],targets['human_future_register_images'][:,frames],rtol=0,atol=0)
    torch.testing.assert_close(captured['pixels'][:,1:],targets['future_register_images'][:,:,frames],rtol=0,atol=0)
    sigma=model.schedule.sigma(captured['times'])[...,None,None]
    anchor=captured['target'][:,0].flatten(1,2)[:,None].expand_as(captured['noisy_register'])
    torch.testing.assert_close(captured['noisy_register'],(1-sigma)*anchor,rtol=0,atol=0)
    losses=agent.compute_loss(features,targets,output);assert torch.isfinite(losses['loss'])
    losses['loss'].backward()
    assert model.action_dit.register_head.weight.grad.abs().sum()>0
    assert all(p.grad is None for p in model.ema_teacher.parameters())
    # NAVSIM inference cannot depend on future ground truth or D8 labels.
    monkeypatch.setattr(model.ema_teacher,'forward',lambda *args:pytest.fail('Inference encoded future GT'))
    with torch.no_grad():
        result=agent(features)
    assert result['proposals'].shape==(1,count,8,3)
    assert result['predicted_registers'].shape==(1,count,len(frames),4,16)


def cached_sources(tmp_path):
    token='0123456789abcdef';gt=tmp_path/'gt';video=tmp_path/'video';cache=tmp_path/'cache'
    folder=gt/token;folder.mkdir(parents=True)
    video.mkdir();cache.mkdir()
    poses=np.broadcast_to(np.arange(8,dtype=np.float32)[:,None,None],(8,8,3)).copy()
    padded=[False,True,False,False,True,False,False,False]
    np.save(folder/'gt_trajectories.npy',poses)
    np.save(folder/'gt_valid_mask.npy',np.ones(8,bool))
    np.save(folder/'gt_like_mask.npy',np.zeros(8,bool))
    info=dict(gt_padded=padded,gt_labels=['slot'+str(i) for i in range(8)],
              selected_indices=list(range(10,18)),target_times=(np.arange(1,9)*.5).tolist())
    (folder/'trajectory.json').write_text(json.dumps(info));(folder/'complete.json').write_text('{}')
    metadata=dict(schema='diverse8_future_rgb_v1',token=token,size_wh=[16,16],times=info['target_times'],
                  source_gt_root=str(gt.resolve()),source_rollouts=str(video.resolve()),slots=[])
    path=cache/token[:2]/(token+'.zip');path.parent.mkdir()
    with zipfile.ZipFile(path,'w') as z:
        for slot in np.flatnonzero(~np.array(padded)):
            names=[]
            for t,index in enumerate(range(5,41,5)):
                name=f'slot_{slot}/frame_{index}.png';names.append(name)
                b=BytesIO();Image.fromarray(np.full((16,16,3),slot*20+t,np.uint8)).save(b,format='PNG')
                z.writestr(name,b.getvalue())
            metadata['slots'].append(dict(slot=int(slot),label=info['gt_labels'][slot],
                candidate_index=info['selected_indices'][slot],trajectory=poses[slot].tolist(),
                frame_indices=list(range(5,41,5)),images=names))
        z.writestr('metadata.json',json.dumps(metadata))
    return token,gt,video,cache


def reader(gt,video,cache,count=None):
    options=dict(path=str(gt),top_k=8,missing_policy='ignore')
    if count is not None:options['supervision_top_k']=count
    return DiverseFutureRegisterTargetBuilder(OmegaConf.create(options),OmegaConf.create(dict(
        frames_root=str(cache),rollouts_root=str(video),image_size=[16,16],sensor_blobs_path='unused',
        build_missing_cache=False)))


@pytest.mark.parametrize('count',[2,4])
def test_sparse_d8_subset_retains_its_own_future_and_masks_unused_trajectories(tmp_path,count):
    token,gt,video,cache=cached_sources(tmp_path);source=reader(gt,video,cache).load(token)
    subset_reader=reader(gt,video,cache,count);subset=subset_reader.load(token)
    selected=[0,2] if count==2 else [0,2,3,5]
    assert subset['pseudo_expert_mask'].nonzero().flatten().tolist()==selected
    assert torch.equal(subset['diverse_gt_source_mask'],source['pseudo_expert_mask'])
    assert subset['future_register_valid'].any(-1).nonzero().flatten().tolist()==selected
    assert subset_reader.get_unique_name()!=reader(gt,video,cache).get_unique_name()
    for slot in selected:
        torch.testing.assert_close(subset['pseudo_experts'][slot],source['pseudo_experts'][slot],rtol=0,atol=0)
        torch.testing.assert_close(subset['future_register_images'][slot],source['future_register_images'][slot],rtol=0,atol=0)
        assert subset['future_register_images'][slot,0].float().mean()==slot*20
    assert not subset['pseudo_experts'][~subset['pseudo_expert_mask']].any()
    assert not subset['future_register_images'][~subset['pseudo_expert_mask']].any()
    # Averaging is over selected valid trajectories, not all eight source slots.
    predictions=torch.zeros(1,1,8,3)
    expected=sum(3*slot for slot in selected)/count
    torch.testing.assert_close(multi_expert_coverage_loss(predictions,subset['pseudo_experts'][None],
                               subset['pseudo_expert_mask'][None]),torch.tensor(float(expected)))


@pytest.mark.parametrize('count',[2,4])
def test_selected_gt_and_its_paired_future_match_the_same_candidate(monkeypatch,tmp_path,sample,count):
    token,gt,video,cache=cached_sources(tmp_path)
    loaded=reader(gt,video,cache,count).load(token)
    features,targets=sample;targets=auxiliary(targets)
    for k,v in loaded.items():targets[k]=v[None]
    targets['future_register_images']=torch.nn.functional.interpolate(
        loaded['future_register_images'].flatten(0,1).float(),size=(32,32)).to(torch.uint8).reshape(1,8,8,3,32,32)
    agent=tiny_agent(monkeypatch,'a28_diverse'+str(count));model=agent._drivor_model
    output=agent.forward_train(features,targets)
    assert (output['_diverse_matched_indices']>=0).sum()==count
    assert torch.equal(output['_register_matched_indices'][:,1:],output['_diverse_matched_indices'])
    assert output['_flow_diagnostics']['future_register_gt_count']==1+count
    assert output['_flow_diagnostics']['diverse_gt_count']==count
    losses=agent.compute_loss(features,targets,output)
    torch.testing.assert_close(losses['trajectory_loss'],losses['human_trajectory_loss']+.5*losses['diverse_gt_loss'])
    losses['future_register_loss'].backward()
    assert model.action_dit.register_head.weight.grad.abs().sum()>0


@pytest.mark.parametrize('frames',FRAMES.values())
@pytest.mark.parametrize('checkpointing',[False,True])
def test_selected_physical_times_preserve_baseline_rope_and_attention_direction(frames,checkpointing):
    base=ActionDiT(hidden_dim=8,ffn_dim=16,freq_dim=8,num_heads=2,attn_head_dim=4,num_layers=2,
                   context_dim=8,use_gradient_checkpointing=checkpointing)
    model=ActionRegisterDiT(base,6,future_frames=4,future_frame_indices=frames).train()
    expected=torch.cat((torch.arange(8),8+(torch.tensor(frames)[:,None]*4+torch.arange(4)[None]).flatten()))
    assert torch.equal(model.rope_positions,expected)
    value=torch.randn(2,24,8)
    rotated=apply_rope(value,2,positions=model.rope_positions).reshape(2,24,2,4).transpose(1,2)
    torch.testing.assert_close(rotated,reference_rotation(value,2,expected),rtol=1e-6,atol=1e-6)
    a=torch.randn(1,3,8,3,requires_grad=True);r=torch.randn(1,3,16,6,requires_grad=True)
    rest=(torch.full((1,3),350.),torch.randn(1,7,8),torch.randn(1,8))
    action,future=model(a,r,*rest);changed,_=model(a,r+100,*rest)
    torch.testing.assert_close(action,changed,rtol=0,atol=0)
    blocked,=torch.autograd.grad(action.sum(),r,retain_graph=True);assert not blocked.any()
    live,=torch.autograd.grad(future.square().sum(),a,retain_graph=True);assert live.abs().sum()>0
    future.square().mean().backward()
    assert model.future_time_embedding.grad[list(frames)].abs().sum()>0
    unused=list(set(range(8))-set(frames));assert not model.future_time_embedding.grad[unused].any()


def test_default_eight_frames_preserve_weights_rng_and_forward():
    base=ActionDiT(hidden_dim=8,ffn_dim=16,freq_dim=8,num_heads=2,attn_head_dim=4,num_layers=2,context_dim=8)
    torch.manual_seed(2);legacy=ActionRegisterDiT(deepcopy(base),6).eval();rng=torch.get_rng_state()
    torch.manual_seed(2);explicit=ActionRegisterDiT(deepcopy(base),6,future_frame_indices=tuple(range(8))).eval()
    assert torch.equal(rng,torch.get_rng_state()) and legacy.state_dict().keys()==explicit.state_dict().keys()
    for k,v in legacy.state_dict().items():torch.testing.assert_close(v,explicit.state_dict()[k],rtol=0,atol=0)
    args=(torch.randn(1,3,8,3),torch.randn(1,3,32,6),torch.full((1,3),350.),torch.randn(1,7,8),torch.randn(1,8))
    for x,y in zip(legacy(*args),explicit(*args)):torch.testing.assert_close(x,y,rtol=0,atol=0)


@pytest.mark.parametrize('bad',[[0,0,1,2],[3,1],[8],[-1],[True],[],[1.5]])
def test_future_time_grid_rejects_ambiguous_times(bad):
    with pytest.raises(ValueError,match='increasing unique integers'):future_frame_indices(dict(frame_indices=bad))


def test_time_selection_keeps_action_targets_and_the_input_dictionary_intact(sample):
    _,targets=sample;selected=select_future_inputs(targets,(1,3,5,7))
    assert selected['trajectory'] is targets['trajectory']
    assert selected['pseudo_experts'] is targets['pseudo_experts']
    assert targets['human_future_register_images'].shape[1]==8
    assert select_future_inputs(targets,tuple(range(8))) is targets


@pytest.mark.parametrize('number,variant',enumerate(VARIANTS,1))
def test_real_launchers_select_a28_pretraining_and_seed2_on_both_sides(tmp_path,number,variant):
    fake=tmp_path/'python';fake.write_text(f'#!{sys.executable}\nimport json,sys\n'
        'from hydra._internal.utils import get_args_parser\n'
        'entry = next(i for i, arg in enumerate(sys.argv) if arg.endswith(".py"))\n'
        'get_args_parser().parse_args(sys.argv[entry+1:])\n'
        'print(json.dumps(sys.argv[1:]))\n');fake.chmod(0o755)
    data=tmp_path/'data';metrics=tmp_path/'metrics'
    for p in (data/'navsim_logs/test',data/'sensor_blobs/test',metrics/'metadata'):p.mkdir(parents=True)
    ckpt=tmp_path/'last.ckpt';ckpt.touch()
    env=clean_environment();env.update(DRIVOR_PYTHON=str(fake),OPENSCENE_DATA_ROOT=str(data),
        NAVSIM_TEST_METRIC_CACHE_PATH=str(metrics),DRIVOR_GAPFILL_OUTPUT_ROOT=str(tmp_path/'exp'),
        NNODES='8',NPROC_PER_NODE='8',NODE_RANK='0')
    args=['bash',str(ROOT/'scripts/training/run_drivor_a28_count_time_train_eval.sh'),str(number),
          'seed=99','--cfg','job','--package','agent']
    p=subprocess.run(args,env=env,text=True,capture_output=True,timeout=20);assert p.returncode==0,p.stderr
    training=json.loads(p.stdout)
    assert 'agent=drivoR_gapfill_'+variant in training and '--config-name=gapfill_'+variant in training
    assert [a for a in training if a.startswith('seed=')][-1]=='seed=2'
    assert any(a.startswith('agent.config.action_dit.pretrained_path=') and a.endswith('_3outdim.pt') for a in training)
    assert 'agent.num_gpus=64' in training and 'train_test_split=navtrain' in training
    p=subprocess.run(['bash',str(ROOT/'scripts/evaluation/run_drivor_gapfill_evaluation.sh'),variant,str(ckpt),
                      '--cfg','job','--package','agent'],env=env,text=True,capture_output=True,timeout=20)
    assert p.returncode==0,p.stderr
    evaluation=json.loads(p.stdout)
    assert 'agent=drivoR_gapfill_'+variant in evaluation
    assert [a for a in evaluation if a.startswith('seed=')][-1]=='seed=2'
    assert 'trainer.params.precision=32-true' in evaluation
    if number <= 3:
        assert [a for a in evaluation if a.startswith('agent.config.proposal_num=')][-1] == \
            f'agent.config.proposal_num={(16,32,128)[number-1]}'
