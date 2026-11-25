"""Avoid repeated graph scans in DeepSpeed ZeRO's per-parameter hooks."""

from functools import wraps
import logging

import torch


logger = logging.getLogger(__name__)


def cache_parameter_count_per_graph(count_parameters):
    """Reuse the count for the same parameter list and autograd graph task.

    DeepSpeed calls this function from every parameter's gradient hook. The
    participating nodes are fixed for a graph task, including unused parameters.
    A new backward or a reentrant checkpoint gets a different task ID and is
    counted again. Only integer IDs and a count are retained, never tensors or
    autograd graphs. Keeping a single entry also bounds the cache during training.
    """
    cached = None

    @wraps(count_parameters)
    def count(parameters):
        nonlocal cached
        graph_id = torch._C._current_graph_task_id()
        if graph_id < 0:
            # Preserve DeepSpeed's error outside a backward hook.
            return count_parameters(parameters)
        key = (id(parameters), graph_id)
        entry = cached
        if entry is not None and entry[0] == key:
            return entry[1]
        result = count_parameters(parameters)
        cached = (key, result)
        return result

    count._drivor_graph_count_cache = True
    return count


def enable_deepspeed_gradient_count_cache(strategy, *, enabled=True):
    """Install in each training process before ZeRO creates its gradient hooks.

    The patch is confined to the ZeRO-1/2 module in this process. DDP and the
    installed DeepSpeed source files are unchanged.
    """
    if not enabled:
        return False

    from pytorch_lightning.strategies import DeepSpeedStrategy

    if not isinstance(strategy, DeepSpeedStrategy):
        return False

    from deepspeed.runtime.zero import stage_1_and_2

    original = getattr(stage_1_and_2, "count_used_parameters_in_backward", None)
    if original is None:
        logger.info("DeepSpeed has no per-hook parameter counter; cache not needed")
        return False
    if not getattr(original, "_drivor_graph_count_cache", False):
        stage_1_and_2.count_used_parameters_in_backward = cache_parameter_count_per_graph(original)
        logger.info("DeepSpeed ZeRO gradient count cache enabled: one scan per backward graph task")
    return True
