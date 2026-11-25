"""DINOv2 native patches with the original pretrained position table retained."""
from pathlib import Path

import timm
import torch


def build_native_dinov2(config):
    name = str(config.model_name).removeprefix('timm/')
    if name != 'vit_large_patch14_reg4_dinov2':
        raise ValueError('The patch-teacher ablation uses official DINOv2 ViT-L/14 with registers')
    path = Path(config.model_weights)
    if not path.is_file():
        raise FileNotFoundError(f'Official DINOv2 ViT-L weights missing: {path}')
    model = timm.create_model(name, pretrained=False, img_size=518,
                             dynamic_img_size=True, dynamic_img_pad=False, num_classes=0)
    source = torch.load(path, map_location='cpu', weights_only=True, mmap=True)
    if not isinstance(source, dict) or not all(isinstance(v, torch.Tensor) for v in source.values()):
        raise ValueError('Expected the official tensor-only DINOv2 backbone checkpoint')
    required = {'mask_token', 'register_tokens', 'cls_token', 'pos_embed'}
    if not required.issubset(source):
        raise ValueError('Expected official dinov2_vitl14_reg4_pretrain.pth keys')
    # Exact timm/official DINOv2 register conversion: CLS owns its pretrained
    # position, whereas the register tokens never receive absolute positions.
    state = {k: v for k, v in source.items() if k not in required}
    state['reg_token'] = source['register_tokens']
    state['cls_token'] = source['cls_token'] + source['pos_embed'][:, 0]
    state['pos_embed'] = source['pos_embed'][:, 1:]
    model.load_state_dict(state, strict=True, assign=True)
    # Keep the 37x37 pretrained table, interpolating it natively per forward.
    # Conv2d uses complete patches: 384 -> 27x27, 672x1152 -> 48x82.
    # No image resize or padding is applied; partial right/bottom patches are
    # not produced. Setting img_size=None permits this explicit valid-conv
    # geometry while retaining grid_size=(37,37) for position interpolation.
    model.patch_embed.img_size = None
    model.load_report = dict(path=str(path.resolve()), source_tensors=len(source),
                             loaded_tensors=len(state), ignored_keys=['mask_token'],
                             position_grid=[37, 37], patch_edge_policy='native_valid_convolution')
    return model
