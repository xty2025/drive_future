"""A28 nuScenes val zero-shot: official features, learned scorer, BF16/Flash/2 steps.

Prepare metadata once on CPU, then shard independent current-frame anchors across GPUs.
GT/eligibility/collision are frozen from FastWam_re; model output is already metric XYH.
No training, oracle-based candidate selection, future images, or trajectory rescaling.
"""
from __future__ import annotations

import argparse
from dataclasses import asdict
import hashlib
import json
import os
import resource
from pathlib import Path
import sys
import time

import numpy as np
import torch
import nuscenes_reference as ref

ROOT = Path('/cpfs29jb/data/zhaozc/project/drive_future')


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + '.tmp')
    def encode(item):
        if isinstance(item, np.ndarray):
            return item.tolist()
        if isinstance(item, np.generic):
            return item.item()
        raise TypeError(type(item).__name__)
    temporary.write_text(json.dumps(value, indent=2, default=encode, allow_nan=False) + '\n')
    temporary.replace(path)


def digest(path):
    result = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(4 << 20), b''):
            result.update(block)
    return result.hexdigest()


def prepare(args):
    Quaternion, NuScenes, get_scenes_of_split, quaternion_yaw = ref._load_nuscenes_devkit()
    nusc = NuScenes(version='v1.0-trainval', dataroot=args.dataroot, verbose=True)
    names = list(get_scenes_of_split('val', nusc))
    caches = []
    for index, name in enumerate(names):
        caches.append(ref._build_nuscenes_scene_cache(
            nusc=nusc, scene_name=name, camera_name='CAM_FRONT',
            quaternion_ctor=Quaternion, quaternion_yaw_fn=quaternion_yaw))
        if index % 25 == 0:
            print(json.dumps({'event': 'prepare', 'scenes': index + 1, 'total': len(names)}), flush=True)
    refs = ref._build_sample_refs(caches)
    tokens = [caches[s].token_states[a].token for s, a in refs]
    if not refs or len(tokens) != len(set(tokens)):
        raise RuntimeError('Empty or duplicated nuScenes sample set')
    payload = dict(split='val', version='v1.0-trainval', dataroot=args.dataroot,
                   metric_horizons_s=[1, 2, 3], min_future_points=6,
                   scene_caches=[asdict(c) for c in caches], sample_refs=refs,
                   token_sha256=hashlib.sha256('\n'.join(tokens).encode()).hexdigest())
    write_json(args.output / 'scene_cache.json', payload)
    write_json(args.output / 'sample_manifest.json', dict(
        num_scenes=len(caches), num_samples=len(refs), token_sha256=payload['token_sha256'],
        metadata_source=args.dataroot, split='val', horizons_s=[1, 2, 3],
        eligibility='six future keyframes plus actual 3-second timestamp coverage',
        tokens=tokens))
    print(json.dumps({'event': 'prepared', 'scenes': len(caches), 'anchors': len(refs)}), flush=True)


def load_scene_cache(path):
    data = json.loads(Path(path).read_text())
    caches = []
    for item in data['scene_caches']:
        states = []
        for state in item['token_states']:
            for field in ('camera_intrinsics', 'cam2ego_rotation', 'cam2ego_translation'):
                if state[field] is not None:
                    state[field] = np.asarray(state[field], dtype=np.float64)
            states.append(ref._NuScenesTokenState(**state))
        caches.append(ref._NuScenesSceneCache(item['scene_name'], states,
                                             np.asarray(item['timestamps_s'], dtype=np.float64)))
    return caches, data['sample_refs'], data


def build_features(agent, image, anchor, velocity, acceleration, command, device):
    """Use the training feature builder including PIL resize and ImageNet normalization."""
    from navsim.common.dataclasses import AgentInput, Camera, Cameras, EgoStatus
    cameras = {name: Camera(image=None) for name in (
        'cam_f0', 'cam_l0', 'cam_l1', 'cam_l2', 'cam_r0', 'cam_r1', 'cam_r2', 'cam_b0')}
    cameras['cam_f0'] = Camera(image=np.asarray(image), intrinsics=anchor.camera_intrinsics,
                             sensor2lidar_rotation=anchor.cam2ego_rotation,
                             sensor2lidar_translation=anchor.cam2ego_translation)
    ego = EgoStatus(ego_pose=np.zeros(3, dtype=np.float64),
                    ego_velocity=velocity, ego_acceleration=acceleration, driving_command=command)
    agent_input = AgentInput(ego_statuses=[ego], cameras=[Cameras(**cameras)], lidars=[])
    features = {}
    for builder in agent.get_feature_builders():
        features.update(builder.compute_features(agent_input))
    return {key: value.unsqueeze(0).to(device) for key, value in features.items()}


def score_prediction(pred_traj, cache, anchor_idx):
    """Exact FastWAM grids and collision exclusions; accepts metric [8,3] output."""
    anchor = cache.token_states[anchor_idx]
    future = ref._select_future_states(cache, anchor_idx)
    anchor_xyh = np.array([anchor.ego_x, anchor.ego_y, anchor.ego_yaw], dtype=np.float64)
    future_global = np.array([[s.ego_x, s.ego_y, s.ego_yaw] for s in future], dtype=np.float64)
    local = ref._build_local_xyh(future_global, anchor_xyh)
    future_times = np.array([s.timestamp_s - anchor.timestamp_s for s in future], dtype=np.float64)
    gt_times = np.concatenate([np.zeros(1), future_times])
    gt_traj = np.concatenate([np.zeros((1, 3), dtype=np.float32), local])
    score_times = np.arange(1, 7, dtype=np.float64) / 2.0
    pred_times = np.arange(1, 9, dtype=np.float64) / 2.0
    pred_score = ref._resample_xyh(pred_traj, pred_times, score_times)
    gt_score = ref._resample_xyh(gt_traj, gt_times, score_times)
    occupancy = ref._build_bev_occupancy_from_future_states(
        future, anchor_x=anchor.ego_x, anchor_y=anchor.ego_y, anchor_yaw=anchor.ego_yaw,
        bev_res_m=ref._BEV_LEGACY_RES_M)
    pred_xy = np.full((len(future), 2), np.nan, dtype=np.float32)
    for i, timestamp in enumerate(future_times):
        point = ref._interp_xyh_at_horizon(pred_traj, pred_times, float(timestamp))
        if point is not None:
            pred_xy[i] = point[:2]
    collision_options = dict(ego_length_m=4.084, ego_width_m=1.85,
                             bev_res_m=ref._BEV_LEGACY_RES_M,
                             ego_front_shift_m=ref._LEGACY_EGO_FRONT_SHIFT_M)
    pred_coll = ref._compute_policy_bev_collision_flags(pred_xy, occupancy, **collision_options)
    gt_coll = ref._compute_policy_bev_collision_flags(local[:, :2], occupancy, **collision_options)
    row = dict(future_frames_gt=len(future))
    for horizon in (1, 2, 3):
        pred_h = ref._interp_xyh_at_horizon(pred_traj, pred_times, horizon)
        gt_h = ref._interp_xyh_at_horizon(gt_traj, gt_times, horizon)
        row[f'l2_{horizon}s_m'] = float(np.linalg.norm(pred_h[:2] - gt_h[:2]))
        row[f'l2_vad_{horizon}s_m'] = ref._compute_l2_vad_with_horizon(
            pred_step_xy_local=pred_score[:, :2], gt_step_xy_local=gt_score[:, :2],
            future_times_s=score_times, horizon_s=horizon)
        row[f'collision_{horizon}s_pct'] = ref._compute_collision_percent_with_horizon(
            pred_step_collision=pred_coll, gt_step_collision=gt_coll,
            future_times_s=future_times, horizon_s=horizon)
    xy_diff = pred_score[:, :2] - gt_score[:, :2]
    heading_diff = np.arctan2(np.sin(pred_score[:, 2] - gt_score[:, 2]),
                              np.cos(pred_score[:, 2] - gt_score[:, 2]))
    row.update(traj_ade=float(np.linalg.norm(xy_diff, axis=-1).mean()),
               traj_fde=float(np.linalg.norm(xy_diff[-1])),
               heading_mae=float(np.abs(heading_diff).mean()))
    # Match the reference: an early first timestamp can leave collision@1s
    # without any interpolable prediction. Keep the sample and count that metric
    # separately. JSON null preserves the missing value without nonstandard NaN.
    for key, value in list(row.items()):
        if not np.isfinite(value):
            if key.startswith('collision_'):
                row[key] = None
            else:
                raise FloatingPointError(f'Nonfinite nuScenes metric: {key}')
    return row, local


class ClosingOssImageReader(ref._OssImageReader):
    """Same image bytes/retries as the reference, with explicit response closure."""
    def read_image(self, filename, retries=10):
        from io import BytesIO
        from PIL import Image
        key = f"{self.root_prefix}/{str(filename).lstrip('/')}"
        last_error = None
        for _ in range(retries):
            try:
                with self._get_bucket().get_object(key) as response:
                    data = response.read()
                with Image.open(BytesIO(data)) as image:
                    return image.convert('RGB')
            except Exception as error:
                last_error = error
                time.sleep(.1)
        raise RuntimeError(f'OSS image read failed: {key}: {last_error}')


def worker(args):
    started = time.monotonic()
    torch.set_num_threads(1)
    torch.cuda.set_device(0)  # Each process sees only its assigned GPU.
    sys.path.insert(0, str(ROOT / 'hugsim_adapters/drivor'))
    import a28_bf16_flash as runtime
    source = runtime.activate_snapshot()
    from hydra.utils import instantiate
    from omegaconf import OmegaConf
    from navsim.planning.training.inference_seed import scene_randomness, scene_seed
    cfg = OmegaConf.load(ROOT / 'hugsim_adapters/drivor/configs' / f'{args.case}_bf16flash2.yaml')
    cfg.agent.config.action_dit.num_inference_steps = 2
    cfg.agent.config.action_dit.pretrained_path = None
    runtime.seed_everything(2)
    os.chdir(source['source'])
    agent = instantiate(cfg.agent)
    restore = runtime.strict_restore(agent, str(cfg.agent.checkpoint_path))
    folder = args.output / args.case
    folder.mkdir(parents=True, exist_ok=True)
    configuration = runtime.configure(
        agent._drivor_model, steps=2, proposal_num=64,
        receipt_path=str(folder / f'bf16_flash_receipt.rank{args.rank:02d}.json'))
    agent.to('cuda:0').eval()
    caches, refs, metadata = load_scene_cache(args.output / 'scene_cache.json')
    num_samples = min(len(refs), args.max_samples) if args.max_samples else len(refs)
    reader = ClosingOssImageReader(args.oss_config, 'ofasys-multimodal-wlcb-5-toshanghai',
                                'anonymous_driving/anuscenes/v1.0')
    can = ref._CanBusProprio(metadata['dataroot'])
    actions = folder / 'pred_actions'
    actions.mkdir(exist_ok=True)
    provenance = dict(source=source, restore=restore, configuration=configuration,
                      rank=args.rank, world_size=args.world_size,
                      input='anchor CAM_FRONT; zero local pose3 + CAN velocity2 + acceleration2 + command4',
                      command='official future lateral offset, threshold 2m, [left,straight,right,unknown]',
                      selection='learned A28 scorer, no GT/oracle selection', steps=2, seed=2,
                      trajectory_units='metres, radians; model output used directly')
    write_json(folder / f'runtime.rank{args.rank:02d}.json', provenance)
    path = folder / f'per_sample.rank{args.rank:02d}.jsonl'
    all_indices = list(range(args.rank, num_samples, args.world_size))
    existing = []
    if path.exists():
        if not args.resume:
            raise FileExistsError(f'Refusing to overwrite existing results: {path}')
        existing = [json.loads(line) for line in path.read_text().splitlines()]
        if [r['index'] for r in existing] != all_indices[:len(existing)]:
            raise RuntimeError('Resume shard must be a complete prefix of its rank indices')
        if not all(r['valid'] and r['token'] == caches[refs[r['index']][0]].token_states[refs[r['index']][1]].token for r in existing):
            raise RuntimeError('Resume shard contains failed or mismatched samples')
    count, failed = len(existing), 0
    indices = all_indices[count:]
    viz_stride = max(1, num_samples // 50)
    with path.open('a' if path.exists() and args.resume else 'x') as stream:
        for idx in indices:
            scene_idx, anchor_idx = refs[idx]
            cache = caches[scene_idx]
            anchor = cache.token_states[anchor_idx]
            row = dict(index=idx, token=anchor.token, scene=cache.scene_name)
            try:
                future = ref._select_future_states(cache, anchor_idx)
                local = ref._build_local_xyh(
                    np.array([[s.ego_x, s.ego_y, s.ego_yaw] for s in future]),
                    np.array([anchor.ego_x, anchor.ego_y, anchor.ego_yaw]))
                command = ref._command_from_future(local, 2.0)
                velocity, acceleration, reason = can.lookup(cache.scene_name, anchor.timestamp_us)
                image = reader.read_image(anchor.image_path)
                features = build_features(agent, image, anchor, velocity, acceleration, command, 'cuda:0')
                if count == 0:
                    write_json(folder / f'features.rank{args.rank:02d}.json', dict(
                        shapes={k: list(v.shape) for k, v in features.items()},
                        ego_status=features['ego_status'].cpu().tolist(),
                        image_range=[float(features['image'].min()), float(features['image'].max())]))
                    if tuple(features['ego_status'].shape) != (1, 1, 11):
                        raise RuntimeError('A28 ego feature must be pose3, velocity2, acceleration2, command4')
                with torch.no_grad(), scene_randomness(2, anchor.token, 'cuda:0'):
                    prediction = agent.forward(features)
                trajectory = prediction['trajectory'][0].detach().float().cpu().numpy()
                if trajectory.shape != (8, 3) or not np.isfinite(trajectory).all():
                    raise FloatingPointError(f'Invalid trajectory shape/values: {trajectory.shape}')
                metrics, _ = score_prediction(trajectory, cache, anchor_idx)
                row.update(metrics, valid=True, canbus_fallback=reason is not None,
                           canbus_fallback_reason=reason, scene_seed=scene_seed(2, anchor.token),
                           driving_command=command.tolist())
                np.save(actions / f'{anchor.token}.npy', trajectory)
                if idx % viz_stride == 0 and idx // viz_stride < 50:
                    viz = folder / 'viz' / f'{anchor.token}.jpg'
                    viz.parent.mkdir(exist_ok=True)
                    gt = ref._resample_xyh(
                        np.concatenate([np.zeros((1, 3)), local]),
                        np.array([0.] + [s.timestamp_s - anchor.timestamp_s for s in future]),
                        np.arange(1, 7) / 2.)
                    if ref._save_projection_viz(image=image, anchor_state=anchor,
                            pred_xy=trajectory[:6, :2], gt_xy=gt[:, :2], out_path=viz,
                            token=anchor.token, l2_3s=row['l2_3s_m']):
                        row['viz_path'] = str(viz)
                del prediction, features
            except Exception as error:
                failed += 1
                row.update(valid=False, error_type=type(error).__name__, error=str(error))
                import traceback
                traceback.print_exc()
                # First-forward failures are systemic; do not silently fail an entire split.
                if count == 0 or failed >= 10:
                    stream.write(json.dumps(row, allow_nan=False) + '\n')
                    stream.flush()
                    raise
            stream.write(json.dumps(row, allow_nan=False) + '\n')
            stream.flush()
            count += 1
            if count % 25 == 0 or count == len(all_indices):
                progress = dict(rank=args.rank, processed=count, failed=failed, total=len(all_indices),
                                duration_sec=time.monotonic() - started,
                                gpu_peak_allocated_mib=torch.cuda.max_memory_allocated() / 2**20)
                write_json(folder / f'progress.rank{args.rank:02d}.json', progress)
                print(json.dumps(progress), flush=True)
    if count == 0:
        raise RuntimeError('Worker produced no samples')


def summarize(args):
    folder = args.output / args.case
    manifest = json.loads((args.output / 'sample_manifest.json').read_text())
    count = min(manifest['num_samples'], args.max_samples) if args.max_samples else manifest['num_samples']
    rows = []
    for rank in range(args.world_size):
        shard = folder / f'per_sample.rank{rank:02d}.jsonl'
        rows.extend(json.loads(line) for line in shard.read_text().splitlines())
        receipt = json.loads((folder / f'bf16_flash_receipt.rank{rank:02d}.json').read_text())
        if not receipt['ok'] or receipt['steps'] != 2:
            raise RuntimeError(f'BF16/Flash/2-step receipt failed on rank {rank}')
    rows.sort(key=lambda row: row['index'])
    if [r['index'] for r in rows] != list(range(count)):
        raise RuntimeError('Missing or duplicate sample indices')
    if [r['token'] for r in rows] != manifest['tokens'][:count]:
        raise RuntimeError('Sample tokens do not match the frozen nuScenes manifest')
    valid = [r for r in rows if r['valid']]
    metric_names = [f'{prefix}_{h}s_{unit}' for h in (1, 2, 3)
                    for prefix, unit in [('l2', 'm'), ('l2_vad', 'm'), ('collision', 'pct')]]
    metric_names += ['traj_ade', 'traj_fde', 'heading_mae']
    summary = dict(case=args.case, split='val', infer_mode='action_only',
                   num_samples=len(rows), num_valid=len(valid), num_failed=len(rows)-len(valid),
                   num_scenes=manifest['num_scenes'], precision='bf16 autocast, FP32 master weights',
                   attention_backend='FLASH_ATTENTION_ONLY', num_inference_steps=2, proposal_num=64,
                   seed=2, metric_horizons_s=[1, 2, 3], token_sha256=manifest['token_sha256'],
                   num_canbus_fallback=sum(bool(r.get('canbus_fallback')) for r in valid),
                   num_viz=sum(bool(r.get('viz_path')) for r in valid),
                   selection='learned A28 scorer', zero_shot=True, training_performed=False,
                   num_workers=args.world_size, output_dir=str(folder))
    for key in metric_names:
        values = [r[key] for r in valid if r[key] is not None and np.isfinite(r[key])]
        summary[key] = float(np.mean(values)) if values else None
        summary[f'num_finite_{key}'] = len(values)
    for prefix, unit in [('l2', 'm'), ('l2_vad', 'm'), ('collision', 'pct')]:
        summary[f'{prefix}_avg_{unit}'] = float(np.mean([summary[f'{prefix}_{h}s_{unit}']
                                                        for h in (1, 2, 3)])) if valid else None
    runtime = json.loads((folder / 'runtime.rank00.json').read_text())
    summary['checkpoint'] = runtime['restore']['checkpoint']
    summary['checkpoint_epoch'] = runtime['restore']['epoch']
    summary['checkpoint_global_step'] = runtime['restore']['global_step']
    per_sample = folder / 'per_sample.jsonl'
    per_sample.write_text(''.join(json.dumps(row, allow_nan=False) + '\n' for row in rows))
    summary['per_sample_results_path'] = str(per_sample)
    write_json(folder / 'summary.json', summary)
    print(json.dumps(summary), flush=True)
    if len(valid) != count:
        raise RuntimeError(f'Incomplete evaluation: {len(valid)}/{count} valid')


def main():
    soft, hard = resource.getrlimit(resource.RLIMIT_NOFILE)
    target = 1048576 if hard == resource.RLIM_INFINITY else min(hard, 1048576)
    resource.setrlimit(resource.RLIMIT_NOFILE, (max(soft, target), hard))
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=['prepare', 'worker', 'summarize'])
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--case', choices=['a28_repeat', 'a28_trainval'], default='a28_repeat')
    parser.add_argument('--rank', type=int, default=0)
    parser.add_argument('--world-size', type=int, default=1)
    parser.add_argument('--max-samples', type=int)
    parser.add_argument('--resume', action='store_true')
    parser.add_argument('--dataroot', default='/cpfs29jb/data/zhouxin/nuscenes')
    parser.add_argument('--oss-config', default='/mnt/human/shixi/human/oss_config.json')
    args = parser.parse_args()
    {'prepare': prepare, 'worker': worker, 'summarize': summarize}[args.mode](args)


if __name__ == '__main__':
    main()
