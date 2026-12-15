#!/usr/bin/env python3
"""Export PEFT adapter from a *trusted*, single-rank veRL FSDP1 LoRA checkpoint.

Only lora_A/lora_B tensors are saved; the 3B base model is not duplicated.
Use the existing veRL virtual environment. Does not modify the source checkpoint.
"""
from __future__ import annotations
import argparse
import json
import re
from collections import defaultdict
from pathlib import Path

PAT = re.compile(r"^(?P<stem>.+)\.lora_(?P<kind>A|B)(?:\.default)?\.weight$")


def normalize_and_extract(state):
    """State may contain ordinary Tensors or single-rank DTensors."""
    from torch import Tensor
    converted = {}
    modules = set()
    pairs = defaultdict(set)
    other_lora = []
    for key, value in state.items():
        if 'lora_' not in key:
            continue
        match = PAT.fullmatch(key)
        if not match:
            other_lora.append(key)
            continue
        stem, kind = match.group('stem'), match.group('kind')
        name = f'{stem}.lora_{kind}.weight'
        if name in converted:
            raise ValueError(f'Duplicate adapter key after normalization: {name}')
        if hasattr(value, 'to_local'):  # Single-rank FSDP DTensor
            value = value.to_local()
        if not isinstance(value, Tensor):
            raise TypeError(f'Not a tensor: {key} {type(value)}')
        converted[name] = value.detach().cpu().contiguous()
        modules.add(stem.split('.')[-1])
        pairs[stem].add(kind)
    if other_lora:
        raise ValueError(f'Unhandled LoRA tensor keys: {other_lora[:5]}')
    if not converted:
        raise ValueError('No LoRA tensors found. Not a GRPO-LoRA checkpoint?')
    missing = [stem for stem, ab in pairs.items() if ab != {'A', 'B'}]
    if missing:
        raise ValueError(f'Unpaired LoRA A/B keys: {missing[:5]}')
    return converted, sorted(modules)


def export(checkpoint: Path, out: Path, base_model: Path):
    import torch
    from safetensors.torch import save_file
    from peft import LoraConfig

    ck = checkpoint.expanduser().resolve()
    out = out.expanduser().resolve()
    base_model = base_model.expanduser().resolve()
    if not (base_model / 'config.json').is_file():
        raise FileNotFoundError(f'Missing base model: {base_model}')
    if out.exists():
        raise FileExistsError(f'Output already exists: {out} (refusing to overwrite)')
    conf = json.loads((ck / 'fsdp_config.json').read_text(encoding='utf-8'))
    if int(conf.get('world_size', -1)) != 1:
        raise ValueError('This exporter supports world_size=1 only')
    meta = json.loads((ck / 'lora_train_meta.json').read_text(encoding='utf-8'))
    rank, alpha = int(meta['r']), int(meta['lora_alpha'])
    if rank <= 0 or alpha <= 0:
        raise ValueError('Invalid LoRA rank or alpha')
    model_state = ck / 'model_world_size_1_rank_0.pt'
    print(f'Loading trusted checkpoint (CPU, mmap): {model_state}', flush=True)
    state = torch.load(model_state, map_location='cpu', mmap=True, weights_only=False)
    print(f'Checkpoint keys: {len(state)}', flush=True)
    weights, target_modules = normalize_and_extract(state)
    del state
    for name, tensor in weights.items():
        if tensor.ndim != 2:
            raise ValueError(f'Unexpected rank for {name}: {tuple(tensor.shape)}')
        expected = rank if '.lora_A.' in name else rank
        if (tensor.shape[0] if '.lora_A.' in name else tensor.shape[1]) != expected:
            raise ValueError(f'LoRA rank mismatch for {name}: shape={tuple(tensor.shape)} expected={rank}')
    cfg = LoraConfig(r=rank, lora_alpha=alpha, target_modules=target_modules,
                     lora_dropout=0.0, bias='none', task_type='CAUSAL_LM', inference_mode=True)
    cfg.base_model_name_or_path = str(base_model)
    out.mkdir(parents=True, exist_ok=False)
    cfg.save_pretrained(str(out))
    save_file(weights, str(out / 'adapter_model.safetensors'))
    meta_export = {
        'checkpoint': str(ck), 'base_model': str(base_model),
        'rank': rank, 'alpha': alpha, 'adapter_tensors': len(weights),
        'target_modules': target_modules,
        'adapter_bytes': (out / 'adapter_model.safetensors').stat().st_size,
    }
    (out / 'export_info.json').write_text(json.dumps(meta_export, indent=2), encoding='utf-8')
    print(json.dumps(meta_export, indent=2), flush=True)
    print(f'Exported PEFT adapter: {out}', flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--checkpoint', required=True, type=Path, help='.../global_step_100/actor')
    p.add_argument('--base-model', required=True, type=Path)
    p.add_argument('--output', required=True, type=Path)
    a = p.parse_args()
    export(a.checkpoint, a.output, a.base_model)

if __name__ == '__main__':
    main()
