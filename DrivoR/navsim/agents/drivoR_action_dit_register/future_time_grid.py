"""Select future visual targets on A28's fixed +0.5,...,+4.0 second grid."""

from numbers import Integral

import torch


SOURCE_FUTURE_FRAMES = 8
FULL_FUTURE_INDICES = tuple(range(SOURCE_FUTURE_FRAMES))


def future_frame_indices(options):
    indices = tuple(options.get('frame_indices', FULL_FUTURE_INDICES))
    if (not indices or any(isinstance(i, bool) or not isinstance(i, Integral) for i in indices)
            or tuple(sorted(set(indices))) != indices
            or indices[0] < 0 or indices[-1] >= SOURCE_FUTURE_FRAMES):
        raise ValueError('future_register.frame_indices must be increasing unique integers in 0..7')
    return indices


def select_future_inputs(targets, indices):
    """Keep action GTs intact; select the same times for human and diverse RGB.

    The source RGB caches always hold eight frames. Select before teacher
    encoding, so noise anchors and paired regression targets share one grid.
    """
    if tuple(indices) == FULL_FUTURE_INDICES:
        return targets
    result = dict(targets)
    for name, axis in (('human_future_register_images', 1), ('human_future_register_valid', 1),
                       ('future_register_images', 2), ('future_register_valid', 2)):
        if name not in targets:
            continue
        value = targets[name]
        if value.shape[axis] != SOURCE_FUTURE_FRAMES:
            raise ValueError(f'{name} must contain all eight source future frames before selection')
        result[name] = value.index_select(axis, torch.tensor(indices, device=value.device))
    return result
