"""Scene-stable evaluation randomness, independent of GPU rank and batching."""

from contextlib import contextmanager
import random

import numpy as np
import torch


SEED_PROTOCOL = 'navsim_scene_seed_v1'


def scene_seed(base_seed: int, token: str) -> int:
    """NAVSIM tokens are hexadecimal IDs; no Python hash or file hashing is used."""
    return (int(base_seed) + int(str(token), 16)) % (1 << 64)


@contextmanager
def scene_randomness(base_seed: int, token: str, device):
    """Isolate one scene's CPU/CUDA/Python/NumPy RNG without touching other GPUs."""
    device = torch.device(device)
    cuda_devices = ([device.index if device.index is not None else torch.cuda.current_device()]
                    if device.type == 'cuda' else [])
    seed = scene_seed(base_seed, token)
    python_state, numpy_state = random.getstate(), np.random.get_state()
    try:
        with torch.random.fork_rng(devices=cuda_devices):
            random.seed(seed)
            np.random.seed(seed % (1 << 32))
            # torch.manual_seed would also seed every visible CUDA device.
            torch.default_generator.manual_seed(seed)
            if cuda_devices:
                with torch.cuda.device(cuda_devices[0]):
                    torch.cuda.manual_seed(seed)
            yield seed
    finally:
        random.setstate(python_state)
        np.random.set_state(numpy_state)


def select_scene(value, index: int, batch_size: int):
    """Keep a batch dimension when selecting from NAVSIM's collated dictionaries."""
    if isinstance(value, torch.Tensor):
        return value[index:index + 1] if value.ndim and value.shape[0] == batch_size else value
    if isinstance(value, dict):
        return {key: select_scene(item, index, batch_size) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        if len(value) == batch_size and all(isinstance(item, (str, bytes, int, float)) for item in value):
            selected = [value[index]]
        else:
            selected = [select_scene(item, index, batch_size) for item in value]
        return tuple(selected) if isinstance(value, tuple) else selected
    return value
