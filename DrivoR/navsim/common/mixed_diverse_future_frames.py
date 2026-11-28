"""Nested D16/D32 RGB caches with explicit global-slot video provenance."""

from io import BytesIO
import hashlib
import json
from pathlib import Path
import tempfile
import zipfile

import numpy as np
from PIL import Image

from .diverse_future_frames import TIMES, FRAME_INDICES, decode_future_frames


SCHEMA = 'mixed_diverse_future_rgb_v2'


def normalized_rollout_sources(sources, top_k):
    """Every source GT slot has exactly one producer; never renumber new slots."""
    result = []
    for source in sources:
        start, end = int(source['slot_start']), int(source['slot_end'])
        if not 0 <= start < end:
            raise ValueError('Invalid mixed-rollout slot interval')
        entry = dict(slot_start=start, slot_end=end,
                     gt_root=str(Path(source['gt_root']).resolve()),
                     rollouts_root=str(Path(source['rollouts_root']).resolve()))
        for key in ('gt_root', 'rollouts_root'):
            if not Path(entry[key]).is_dir():
                raise FileNotFoundError(f'Mixed-rollout {key} not found: {entry[key]}')
        result.append(entry)
    if any(sum(s['slot_start'] <= slot < s['slot_end'] for s in result) != 1
           for slot in range(top_k)):
        raise ValueError('Mixed-rollout sources must cover every top_k slot exactly once')
    return sorted(result, key=lambda s: s['slot_start'])


def slot_source(sources, slot):
    return next(s for s in sources if s['slot_start'] <= slot < s['slot_end'])


def _source(folder):
    complete = json.loads((folder / 'complete.json').read_text())
    raw = (folder / 'trajectory.json').read_bytes()
    info = json.loads(raw)
    if (not np.allclose(info['target_times'], TIMES, atol=1e-6, rtol=0)
            or info.get('sparse_coordinate_frame') != 'current_ego_rear_axle'):
        raise ValueError(f'Mixed future GT times/coordinate frame mismatch: {folder}')
    if complete.get('generation_identity') != info.get('generation_identity'):
        raise ValueError(f'Mixed future GT generation identity mismatch: {folder}')
    poses = np.load(folder / 'gt_trajectories.npy', allow_pickle=False)
    valid = np.load(folder / 'gt_valid_mask.npy', allow_pickle=False).astype(bool)
    dense = np.load(folder / 'selected_ego_poses_global.npy', allow_pickle=False)
    padded = np.asarray(info['gt_padded'], bool)
    if (poses.shape != (len(valid), 8, 3) or padded.shape != valid.shape
            or dense.shape != (len(valid), 41, 3)):
        raise ValueError(f'Mixed future GT shape mismatch: {folder}')
    return dict(info=info, poses=poses, valid=valid & ~padded, dense=dense,
                annotation_sha256=hashlib.sha256(raw).hexdigest())


def extract_mixed_diverse_scene_frames(token, gt_root, sources, frames_root, size=(384, 384)):
    """Check target/producer/video motion before atomically publishing the ZIP.

    D16's new slots were rendered from D32; equality is checked per global slot,
    including dense world-frame poses, rather than comparing whole-file hashes.
    A scene with no valid new slots never needs a new-video scene directory.
    """
    output = Path(frames_root) / token[:2] / (token + '.zip')
    if output.is_file():
        return output
    target = _source(Path(gt_root) / token)
    slots = np.flatnonzero(target['valid'])
    manifest = dict(schema=SCHEMA, token=token, size_wh=list(size), times=TIMES.tolist(),
                    source_gt_root=str(Path(gt_root).resolve()), rollout_sources=sources,
                    target_generation_identity=target['info'].get('generation_identity'),
                    target_annotation_sha256=target['annotation_sha256'], slots=[])
    producers, completions = {}, {}
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=output.parent, prefix=token+'.', suffix='.tmp', delete=False) as tmp:
        temporary = Path(tmp.name)
    try:
        with zipfile.ZipFile(temporary, 'w', compression=zipfile.ZIP_STORED) as archive:
            for slot in slots:
                slot = int(slot)
                policy = slot_source(sources, slot)
                gt_folder = Path(policy['gt_root']) / token
                if policy['gt_root'] not in producers:
                    producers[policy['gt_root']] = _source(gt_folder)
                producer = producers[policy['gt_root']]
                label = target['info']['gt_labels'][slot]
                candidate = int(target['info']['selected_indices'][slot])
                if (slot >= len(producer['valid']) or not producer['valid'][slot]
                        or label != producer['info']['gt_labels'][slot]
                        or candidate != int(producer['info']['selected_indices'][slot])
                        or not np.allclose(target['poses'][slot], producer['poses'][slot], atol=1e-5, rtol=0)
                        or not np.allclose(target['dense'][slot], producer['dense'][slot], atol=1e-7, rtol=0)):
                    raise ValueError(f'Nested target/producer trajectory mismatch: {token}/{slot}')
                video_folder = Path(policy['rollouts_root']) / token
                if policy['rollouts_root'] not in completions:
                    complete = json.loads((video_folder / 'completion.json').read_text())
                    if complete.get('status') != 'COMPLETE':
                        raise ValueError(f'Incomplete mixed future videos: {video_folder}')
                    completions[policy['rollouts_root']] = complete
                folder = video_folder / f'trajectory_{slot}'
                metadata = json.loads((folder / 'metadata.json').read_text())
                # The main D8 root also contains explicitly merged history-3
                # scenes. Their annotations/videos retain the supplement root.
                annotation_root = str((gt_folder / 'trajectory.json').resolve().parent.parent)
                if (not metadata.get('valid') or not metadata.get('source_valid')
                        or metadata.get('source_padded') or metadata.get('token') != token
                        or int(metadata['trajectory_index']) != slot
                        or metadata['trajectory_label'] != label
                        or int(metadata['source_selected_candidate_index']) != candidate
                        or str(Path(metadata['source_dataset']).resolve()) not in (policy['gt_root'], annotation_root)
                        or metadata.get('is_human_gt_fallback') or metadata.get('video_is_observed_gt')):
                    raise ValueError(f'Mixed GT/video slot or candidate mismatch: {token}/{slot}')
                if (int(metadata.get('source_slot', slot)) != slot
                        or int(metadata.get('source_candidate_index', candidate)) != candidate):
                    raise ValueError(f'Mixed video global slot mismatch: {token}/{slot}')
                times = np.load(folder / 'pose_times_s.npy', allow_pickle=False)
                motion = np.load(folder / 'ego_pose_global.npy', allow_pickle=False)
                if (times.shape != (41,) or not np.allclose(times, np.arange(41)*.1, atol=1e-5, rtol=0)
                        or motion.shape != (41, 3) or not np.isfinite(motion).all()
                        or not np.allclose(motion, target['dense'][slot], atol=1e-7, rtol=0)):
                    raise ValueError(f'Mixed video time/motion mismatch: {token}/{slot}')
                pixels = decode_future_frames(folder / 'future.mp4', size)
                names = []
                for index, image in zip(FRAME_INDICES, pixels):
                    name = f'slot_{slot}/frame_{index:06d}.jpg'
                    buffer = BytesIO()
                    Image.fromarray(image).save(buffer, format='JPEG', quality=90)
                    archive.writestr(name, buffer.getvalue())
                    names.append(name)
                manifest['slots'].append(dict(slot=slot, label=label, candidate_index=candidate,
                    trajectory=target['poses'][slot].tolist(), frame_indices=FRAME_INDICES, images=names,
                    source_gt_root=policy['gt_root'], source_rollouts=policy['rollouts_root'],
                    producer_annotation_root=annotation_root,
                    source_generation_identity=producer['info'].get('generation_identity'),
                    video_generation_identity=metadata.get('generation_identity_sha256'),
                    motion_sha256=hashlib.sha256(motion.tobytes()).hexdigest()))
            archive.writestr('metadata.json', json.dumps(manifest))
        temporary.replace(output)
    finally:
        temporary.unlink(missing_ok=True)
    return output
