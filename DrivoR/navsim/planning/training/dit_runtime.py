"""Runtime memory/compute policy shared by all DiT modules and MoT experts."""

import logging


logger = logging.getLogger(__name__)


def configure_dit_checkpointing(agent, enabled=None):
    """None preserves each model's config; a bool applies to every DiT expert.

    Modules opt into this interface with `use_gradient_checkpointing`. No model
    size, architecture name, layer count, or hidden dimension is hard-coded.
    """
    if enabled is None:
        return []
    if not isinstance(enabled, bool):
        raise ValueError('runtime.dit_gradient_checkpointing must be true, false, or null')
    changed = []
    for name, module in agent.named_modules():
        if hasattr(module, 'use_gradient_checkpointing'):
            module.use_gradient_checkpointing = enabled
            changed.append(name)
    logger.info('DiT gradient checkpointing override=%s; modules=%s', enabled, changed)
    return changed
