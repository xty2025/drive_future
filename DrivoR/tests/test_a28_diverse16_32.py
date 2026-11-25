"""Nested producer/video/reader seams and H+D16/D32 training/checkpoint shapes."""
from copy import deepcopy
import json
from pathlib import Path
import subprocess
import zipfile

import numpy as np
from omegaconf import OmegaConf
import pytest
import torch

from navsim.common import mixed_diverse_future_frames as mixed
from navsim.agents.drivoR_action_dit_register.diverse_targets import DiverseFutureRegisterTargetBuilder
from test_a28_count_time_ablations import tiny_agent
from test_diverse8_register import compose, sample


def sources(tmp_path, count=32, slots=(0, 2, 7, 8, 15, 31)):
    token = '0123456789abcdef'
    roots = {name: tmp_path/name for name in ('old_gt', 'new_gt', 'target', 'old_video', 'new_video', 'cache')}
    for root in roots.values():
        root.mkdir()
    slots = [i for i in slots if i < count]
    poses = np.broadcast_to(np.arange(32, dtype=np.float32)[:, None, None], (32, 8, 3)).copy()
    dense = np.broadcast_to(np.arange(32, dtype=np.float64)[:, None, None], (32, 41, 3)).copy()
    dense[:, :, 0] += 664000 + np.arange(41)[None, :] * .1
    valid = np.zeros(32, bool); valid[slots] = True
    for name, k in (('old_gt', 8), ('new_gt', 32), ('target', count)):
        folder = roots[name]/token; folder.mkdir()
        generation = 'old' if name == 'old_gt' else 'nested'
        info = dict(token=token, generation_identity=generation,
                    sparse_coordinate_frame='current_ego_rear_axle', target_times=mixed.TIMES.tolist(),
                    selected_indices=(np.arange(k)+100).tolist(), gt_labels=['s'+str(i) for i in range(k)],
                    gt_padded=(~valid[:k]).tolist())
        (folder/'trajectory.json').write_text(json.dumps(info))
        (folder/'complete.json').write_text(json.dumps(dict(generation_identity=generation)))
        for name2, value in (('gt_trajectories', poses[:k]), ('gt_valid_mask', valid[:k]),
                             ('gt_like_mask', np.zeros(k, bool)), ('selected_ego_poses_global', dense[:k])):
            np.save(folder/(name2+'.npy'), value)
    for slot in slots:
        root = roots['old_video' if slot < 8 else 'new_video']
        gt_root = roots['old_gt' if slot < 8 else 'new_gt']
        folder = root/token/f'trajectory_{slot}'; folder.mkdir(parents=True)
        (folder.parent/'completion.json').write_text(json.dumps(dict(status='COMPLETE')))
        meta = dict(token=token, valid=True, source_valid=True, source_padded=False,
                    trajectory_index=slot, source_slot=slot, trajectory_label='s'+str(slot),
                    source_selected_candidate_index=slot+100, source_candidate_index=slot+100,
                    source_dataset=str(gt_root), generation_identity_sha256='video-'+root.name)
        (folder/'metadata.json').write_text(json.dumps(meta))
        np.save(folder/'pose_times_s.npy', np.arange(41)*.1)
        np.save(folder/'ego_pose_global.npy', dense[slot])
        rgb = np.broadcast_to((np.arange(41)*5+slot).astype(np.uint8)[:, None, None, None], (41,16,16,3)).copy()
        subprocess.run(['ffmpeg','-v','error','-y','-f','rawvideo','-pix_fmt','rgb24','-s','16x16','-r','10',
            '-i','pipe:0','-c:v','libx264rgb','-qp','0','-threads','1',str(folder/'future.mp4')],
            input=rgb.tobytes(), capture_output=True, check=True)
    policies = [dict(slot_start=0, slot_end=8, gt_root=str(roots['old_gt']), rollouts_root=str(roots['old_video'])),
                dict(slot_start=8, slot_end=32, gt_root=str(roots['new_gt']), rollouts_root=str(roots['new_video']))]
    reader = DiverseFutureRegisterTargetBuilder(
        OmegaConf.create(dict(path=str(roots['target']), top_k=count, supervision_top_k=count, missing_policy='error')),
        OmegaConf.create(dict(rollout_sources=policies, rollouts_root=str(roots['old_video']),
            frames_root=str(roots['cache']), image_size=[16,16], sensor_blobs_path='unused')))
    return token, roots, reader, slots


@pytest.mark.parametrize('count', [16, 32])
def test_mixed_reader_keeps_sparse_global_slots_times_and_per_slot_provenance(tmp_path, monkeypatch, count):
    token, roots, reader, slots = sources(tmp_path, count)
    result = reader.load(token)
    assert result['future_register_images'].shape == (count,8,3,16,16)
    assert result['pseudo_expert_mask'].nonzero().flatten().tolist() == slots
    assert result['future_register_valid'].any(-1).nonzero().flatten().tolist() == slots
    assert not result['future_register_images'][1].any()
    for slot in slots:
        for t, index in enumerate(mixed.FRAME_INDICES):
            assert abs(result['future_register_images'][slot,t].float().mean().item()-(index*5+slot)) <= 1
    with zipfile.ZipFile(roots['cache']/token[:2]/(token+'.zip')) as archive:
        meta = json.loads(archive.read('metadata.json'))
    assert meta['schema'] == mixed.SCHEMA
    for entry in meta['slots']:
        assert entry['source_gt_root'] == str(roots['old_gt' if entry['slot'] < 8 else 'new_gt'])
        assert entry['candidate_index'] == entry['slot'] + 100
    monkeypatch.setattr(mixed, 'decode_future_frames', lambda *args: pytest.fail('Valid cache re-decoded video'))
    torch.testing.assert_close(reader.load(token)['future_register_images'], result['future_register_images'])


@pytest.mark.parametrize('failure', ['source_dataset', 'candidate', 'motion', 'producer_trajectory', 'missing_video'])
def test_mismatched_new_future_is_rejected_and_never_published(tmp_path, failure):
    token, roots, reader, _ = sources(tmp_path, 16, (0, 8))
    folder = roots['new_video']/token/'trajectory_8'
    if failure in ('source_dataset', 'candidate'):
        meta = json.loads((folder/'metadata.json').read_text())
        meta['source_dataset' if failure == 'source_dataset' else 'source_selected_candidate_index'] = str(roots['target']) if failure == 'source_dataset' else 999
        (folder/'metadata.json').write_text(json.dumps(meta))
    elif failure == 'motion':
        value = np.load(folder/'ego_pose_global.npy', allow_pickle=False); value[5,0] += .1
        np.save(folder/'ego_pose_global.npy', value)
    elif failure == 'producer_trajectory':
        p = roots['new_gt']/token/'gt_trajectories.npy'
        value = np.load(p, allow_pickle=False); value[8,0,0] += 1
        np.save(p, value)
    else:
        (folder/'future.mp4').unlink()
    with pytest.raises((ValueError, RuntimeError)):
        reader.load(token)
    assert not (roots['cache']/token[:2]/(token+'.zip')).exists()
    assert not list((roots['cache']/token[:2]).glob('*.tmp'))


def test_old_only_scene_needs_no_new_video_scene_and_cache_rejects_producer_swap(tmp_path):
    token, roots, reader, _ = sources(tmp_path, 32, (0, 2))
    assert not (roots['new_video']/token).exists()
    assert reader.load(token)['future_register_valid'].sum() == 16
    reader.rollout_sources[0]['rollouts_root'] = str(roots['new_video'])
    with pytest.raises(ValueError, match='source/geometry mismatch'):
        reader.load(token)


def test_explicitly_merged_history3_source_retains_its_actual_annotation_root(tmp_path):
    token, roots, reader, _ = sources(tmp_path, 16, (0, 8))
    supplement = tmp_path/'history3'; supplement.mkdir()
    (roots['old_gt']/token).rename(supplement/token)
    (roots['old_gt']/token).symlink_to(supplement/token, target_is_directory=True)
    folder = roots['old_video']/token/'trajectory_0'
    meta = json.loads((folder/'metadata.json').read_text()); meta['source_dataset'] = str(supplement)
    (folder/'metadata.json').write_text(json.dumps(meta))
    assert reader.load(token)['future_register_valid'].any(-1).nonzero().flatten().tolist() == [0,8]


@pytest.mark.parametrize('count', [16, 32])
def test_configuration_preserves_a28_except_expanded_data_sources(count):
    baseline = OmegaConf.to_container(compose('drivoR_gapfill_original_pretrained_rope').config, resolve=False)
    current = OmegaConf.to_container(compose('drivoR_gapfill_a28_diverse'+str(count)).config, resolve=False)
    for key in ('path', 'top_k', 'supervision_top_k', 'missing_policy'):
        baseline['pseudo_expert'][key] = current['pseudo_expert'][key]
    for key in ('frames_root', 'rollouts_root', 'rollout_sources'):
        baseline['future_register'][key] = current['future_register'][key]
    assert current == baseline
    assert current['pseudo_expert']['top_k'] == current['pseudo_expert']['supervision_top_k'] == count
    assert current['pseudo_expert']['weight'] == .5 and current['proposal_num'] == 64


@pytest.mark.parametrize('count', [16, 32])
def test_training_supervises_all_valid_gt_keeps_64_proposals_and_restores_checkpoint(monkeypatch, sample, tmp_path, count):
    features, original = sample
    targets = deepcopy(original)
    valid = torch.zeros(1,count, dtype=torch.bool); valid[0,[0,7,8,count-1]] = True
    targets['pseudo_experts'] = torch.randn(1,count,8,3).masked_fill(~valid[...,None,None], float('nan'))
    targets['pseudo_expert_mask'] = valid
    targets['future_register_images'] = torch.randint(0,256,(1,count,8,3,32,32),dtype=torch.uint8)
    targets['future_register_valid'] = valid[...,None].expand(-1,-1,8).clone()
    agent = tiny_agent(monkeypatch, 'a28_diverse'+str(count)); model = agent._drivor_model
    seen = {}
    model.ema_teacher.register_forward_hook(lambda module,args,value: seen.update(shape=value.shape, valid=args[1]))
    output = agent.forward_train(features, targets)
    assert output['proposals'].shape == (1,64,8,3)
    assert output['predicted_registers'].shape == (1,64,8,4,16)
    assert seen['shape'] == (1,count+1,8,4,16)
    assert output['_register_matched_indices'].shape == (1,count+1)
    assert (output['_register_matched_indices'][:,1:][~valid] == -1).all()
    losses = agent.compute_loss(features, targets, output)
    assert losses['future_register_gt_count'] == 5 and torch.isfinite(losses['loss'])
    optimizer = agent.get_optimizers()[0]
    losses['loss'].backward(); optimizer.step()
    assert model.ema_teacher.updates == 1
    assert model.action_dit.register_head.weight.grad.abs().sum() > 0
    assert all(p.grad is None for p in model.ema_teacher.parameters())
    checkpoint = tmp_path/'weights.pt'; torch.save(agent.state_dict(), checkpoint)
    restored = tiny_agent(monkeypatch, 'a28_diverse'+str(count))
    restored.load_state_dict(torch.load(checkpoint, weights_only=True))
    for value in (agent, restored):
        monkeypatch.setattr(value._drivor_model.ema_teacher, 'forward', lambda *args: pytest.fail('Inference accessed future GT'))
    with torch.no_grad():
        torch.manual_seed(2); expected = agent(features)
        torch.manual_seed(2); actual = restored(features)
    torch.testing.assert_close(actual['proposals'], expected['proposals'])
    torch.testing.assert_close(actual['pdm_score'], expected['pdm_score'])
