"""DINOv3 backbone for retrieval and LoRA (contract api.backbone_api).

Always transformers AutoImageProcessor/AutoModel from the HF cache (facebook/dinov3-vitb16-pretrain-lvd1689m), never
dino_local: DINO_WEIGHTS points to a nonexistent file and the hub is offline, exactly the 10-16 workaround the
pilot (compute_lora_desc.py, retrieval_vlad_test.forward via dino_local's AutoModel fallback) ran with.

forward() returns
  cls     pooler_output (= last_hidden_state[:, 0] for DINOv3ViTModel), float32 [N, 768]
  tokens  last_hidden_state[:, 1:] ('with_registers': 4 registers + 196 patches = 200, the pilot / Boreas
          codebook) or [:, 5:] ('patch_only', 196), rounded to token_dtype (float16 = the pilot's .half()).
Inputs are PIL images already resized to 224 x 224 by the caller (the resize filter belongs to the setting).
"""
from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Iterable, List, Optional, Tuple

import numpy as np

HF_ENV = {'DINO_WEIGHTS': '/nonexistent/dinov3.pth', 'HF_HUB_OFFLINE': '1', 'TRANSFORMERS_OFFLINE': '1',
          'USE_TF': '0', 'USE_FLAX': '0', 'USE_JAX': '0'}
TOKEN_SLICES = {'with_registers': 1, 'patch_only': 5}   # first token index kept (CLS at 0, registers 1..4)
N_REGISTERS = 4


def set_hf_env() -> None:
    """Environment the cli also sets before heavy imports (offline HF cache, no dino_local raw weights)."""
    for k, v in HF_ENV.items():
        os.environ.setdefault(k, v)


def resolve_device(device: str) -> str:
    import torch
    if device.startswith('cuda') and not torch.cuda.is_available():
        return 'cpu'
    return device


def load_backbone(model_id: str, device: str = 'cpu', adapter_dir: Optional[Path] = None):
    """(processor, model): transformers AutoImageProcessor/AutoModel from the HF cache (never dino_local; set
    DINO_WEIGHTS=/nonexistent/dinov3.pth, HF_HUB_OFFLINE=1); with adapter_dir, PeftModel.from_pretrained."""
    set_hf_env()
    import torch
    from transformers import AutoImageProcessor, AutoModel
    processor = AutoImageProcessor.from_pretrained(model_id)
    try:
        model = AutoModel.from_pretrained(model_id, dtype=torch.float32)          # transformers >= 4.56
    except TypeError:
        model = AutoModel.from_pretrained(model_id, torch_dtype=torch.float32)
    if adapter_dir is not None:
        from peft import PeftModel
        if not (Path(adapter_dir) / 'adapter_config.json').exists():
            raise FileNotFoundError(f'no adapter_config.json in {adapter_dir}')
        model = PeftModel.from_pretrained(model, str(adapter_dir))
    model = model.to(resolve_device(device)).eval()
    return processor, model


def _batches(pils: Iterable[Any], n: int, batch: int):
    buf: List[Any] = []
    for i, pil in enumerate(pils):
        buf.append(pil)
        if len(buf) == batch or i == n - 1:
            yield buf
            buf = []
    if buf:
        yield buf


def forward(processor: Any, model: Any, pils: Iterable[Any], n: int, *, batch: int = 16, device: str = 'cpu',
            want_tokens: bool = False, token_dtype: str = 'float16',
            tokens: str = 'with_registers') -> Tuple[np.ndarray, Optional[np.ndarray]]:
    """CLS = pooler_output (= last_hidden_state[:, 0]) float32 [N, 768]; tokens [N, T, 768] in token_dtype with
    T = 200 ('with_registers', [:, 1:]) or 196 ('patch_only', [:, 5:]). Inputs are already 224 x 224."""
    import torch
    if tokens not in TOKEN_SLICES:
        raise ValueError(f'tokens must be one of {sorted(TOKEN_SLICES)}, got {tokens!r}')
    if token_dtype not in ('float16', 'float32'):
        raise ValueError(f'token_dtype must be float16|float32, got {token_dtype!r}')
    dev = resolve_device(device)
    first = TOKEN_SLICES[tokens]
    cls_out, tok_out, seen = [], [], 0
    with torch.inference_mode():
        for imgs in _batches(pils, n, batch):
            pv = processor(images=imgs, return_tensors='pt')['pixel_values'].to(dev)
            out = model(pixel_values=pv)
            h = out.last_hidden_state
            pooled = getattr(out, 'pooler_output', None)
            cls_out.append((pooled if pooled is not None else h[:, 0]).float().cpu())
            if want_tokens:
                t = h[:, first:]
                tok_out.append(t.half().cpu() if token_dtype == 'float16' else t.float().cpu())
            seen += len(imgs)
    if seen != n:
        raise ValueError(f'forward expected {n} images, got {seen}')
    cls = torch.cat(cls_out).numpy().astype(np.float32) if cls_out else np.zeros((0, 768), np.float32)
    if not want_tokens:
        return cls, None
    tok = torch.cat(tok_out).numpy() if tok_out else np.zeros((0, 0, 768), np.float16)
    return cls, tok


__all__ = ['load_backbone', 'forward', 'set_hf_env', 'resolve_device', 'TOKEN_SLICES']
