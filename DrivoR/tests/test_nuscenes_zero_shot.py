"""Seam checks for nuScenes timestamps, metric horizons and A28 training inputs."""
import ast
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from PIL import Image
import pytest
import torch

import eval_nuscenes_a28 as evaluation
import nuscenes_reference as ref


def cache(times):
    states = [ref._NuScenesTokenState(str(i), t, int(t * 1e6), t, 0., 0., 'image.jpg')
              for i, t in enumerate(times)]
    return ref._NuScenesSceneCache('scene', states, np.asarray(times))


def test_eligibility_requires_actual_three_second_coverage():
    short = cache(np.arange(7) * .49)
    assert ref._build_sample_refs([short]) == []
    long = cache(np.arange(8) * .49)
    assert ref._build_sample_refs([long]) == [(0, 0)]
    assert len(ref._select_future_states(long, 0)) == 7


def test_metric_grid_and_last_two_points_are_excluded():
    scene = cache(np.arange(9) / 2.)
    times = np.arange(1, 9) / 2.
    pred = np.stack([times, times, np.zeros(8)], axis=-1).astype(np.float32)
    metrics, _ = evaluation.score_prediction(pred, scene, 0)
    assert [metrics[f'l2_{h}s_m'] for h in (1, 2, 3)] == [1., 2., 3.]
    assert [metrics[f'l2_vad_{h}s_m'] for h in (1, 2, 3)] == [.75, 1.25, 1.75]
    pred[6:] = 10000
    assert evaluation.score_prediction(pred, scene, 0)[0] == metrics


def test_collision_uses_gt_exclusion_and_horizon_average():
    result = ref._compute_collision_percent_with_horizon(
        pred_step_collision=np.array([1., 1., 0., 1.]),
        gt_step_collision=np.array([1., 0., 0., 0.]),
        future_times_s=np.array([.5, 1., 1.5, 2.]), horizon_s=1.)
    assert result == 50.


def test_local_xyh_keeps_forward_left_and_wraps_heading():
    result = ref._build_local_xyh(np.array([[10., 21., np.pi / 2.]]),
                                  np.array([10., 20., np.pi / 2.]))
    np.testing.assert_allclose(result, [[1., 0., 0.]], atol=1e-7)


def test_actual_training_builder_receives_eleven_ego_features():
    from navsim.agents.drivoR.drivor_features import DrivoRFeatureBuilder
    cfg = SimpleNamespace(image_size=(32, 16), lidar_pc=[])
    agent = SimpleNamespace(get_feature_builders=lambda: [DrivoRFeatureBuilder(cfg)])
    anchor = ref._NuScenesTokenState('f', 0., 0, 0., 0., 0., 'img',
        camera_intrinsics=np.eye(3), cam2ego_rotation=np.eye(3), cam2ego_translation=np.zeros(3))
    image = Image.fromarray(np.full((20, 40, 3), 128, np.uint8))
    result = evaluation.build_features(agent, image, anchor, np.array([1., 2.]),
        np.array([3., 4.]), np.array([0., 1., 0., 0.]), 'cpu')
    assert result['image'].shape == (1, 1, 3, 16, 32)
    torch.testing.assert_close(result['ego_status'], torch.tensor([[[0., 0., 0., 1., 2., 3., 4., 0., 1., 0., 0.]]]))
    expected = (128 / 255. - np.array([.485, .456, .406])) / np.array([.229, .224, .225])
    np.testing.assert_allclose(result['image'][0, 0, :, 0, 0], expected, atol=1e-6)


def test_frozen_reference_helpers_match_fastwam():
    source = Path('/cpfs29jb/data/zhaozc/project/FastWam_re/experiments/navsim/eval_nuscenes_action_only.py')
    original = {n.name: n for n in ast.parse(source.read_text()).body if isinstance(n, (ast.FunctionDef, ast.ClassDef))}
    copied = [n for n in ast.parse(Path(ref.__file__).read_text()).body if isinstance(n, (ast.FunctionDef, ast.ClassDef))]
    for node in copied:
        assert ast.dump(node) == ast.dump(original[node.name]), node.name


def test_reference_missing_collision_is_kept_as_a_valid_prediction():
    scene = cache(np.array([0., .4999, 1.0999, 1.5999, 2.0999, 2.5999, 3.0999, 3.5999]))
    times = np.arange(1, 9) / 2.
    pred = np.stack([times, np.zeros(8), np.zeros(8)], axis=-1).astype(np.float32)
    metrics, _ = evaluation.score_prediction(pred, scene, 0)
    assert metrics['collision_1s_pct'] is None
    assert metrics['collision_2s_pct'] == metrics['collision_3s_pct'] == 0.
    assert all(np.isfinite(metrics[f'l2_{h}s_m']) for h in (1, 2, 3))


def test_oss_image_response_is_closed_after_each_read():
    from io import BytesIO
    buffer = BytesIO()
    Image.new('RGB', (2, 2), color=(10, 20, 30)).save(buffer, format='PNG')
    class Response:
        closed = False
        def __enter__(self): return self
        def __exit__(self, *args): self.closed = True
        def read(self): return buffer.getvalue()
    response = Response()
    reader = evaluation.ClosingOssImageReader.__new__(evaluation.ClosingOssImageReader)
    reader.root_prefix = 'images'
    reader._get_bucket = lambda: SimpleNamespace(get_object=lambda key: response)
    result = reader.read_image('image.png')
    assert response.closed
    assert result.getpixel((0, 0)) == (10, 20, 30)
