"""Offline greedy GSM8K evaluation from the *same Parquet prompts* used by veRL.

Never assemble prompts independently: otherwise base and RL evaluation may
silently use different instructions than the actual reinforcement training.
Only validates on prepared val/test, never on training samples.
"""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import hashlib

from rewards import compute_score, compute_strict_score, extract_answer, extract_strict_answer


def _as_prompt(v):
    if hasattr(v, 'tolist') and not isinstance(v, list):
        v = v.tolist()
    if not isinstance(v, list) or not v:
        raise ValueError('Missing conversation list in prompt field')
    return [{'role': str(x['role']), 'content': str(x['content'])} for x in v]


def run(a):
    import pandas as pd
    import torch
    from transformers import AutoTokenizer, AutoModelForCausalLM

    if a.split == 'test' and not a.allow_test:
        raise ValueError('Official test is sealed. Pass --allow-test only for final frozen evaluation.')
    path = Path(a.prepared_dir) / f'{a.split}.parquet'
    rows = pd.read_parquet(path)
    if a.samples < 0 or a.max_new_tokens <= 0:
        raise ValueError('Invalid sample count or token limit')
    if a.samples > 0:
        rows = rows.iloc[:a.samples]
    if len(rows) == 0:
        raise ValueError('No evaluation samples')
    if not torch.cuda.is_available():
        raise RuntimeError('This evaluator expects an available CUDA GPU')
    torch.manual_seed(a.seed)
    model_path = str(Path(a.model).resolve())
    tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=True, trust_remote_code=False)
    model = AutoModelForCausalLM.from_pretrained(
        model_path, dtype=torch.bfloat16, device_map='cuda:0',
        local_files_only=True, trust_remote_code=False, attn_implementation='sdpa',
    ).eval()
    adapter_path = None
    if a.adapter:
        from peft import PeftModel
        from safetensors import safe_open
        import re
        adapter_path = Path(a.adapter).resolve()
        adapter_weights = adapter_path / 'adapter_model.safetensors'
        adapter_config = adapter_path / 'adapter_config.json'
        if not adapter_weights.is_file() or not adapter_config.is_file():
            raise FileNotFoundError(f'Incomplete PEFT adapter: {adapter_path}')
        model = PeftModel.from_pretrained(model, str(adapter_path), is_trainable=False).eval()
        # Ensure every exported LoRA tensor matches a real parameter in the loaded model.
        actual = set(dict(model.named_parameters()))
        with safe_open(str(adapter_weights), framework='pt', device='cpu') as adapter_file:
            exported = list(adapter_file.keys())
        missing = [k for k in exported if re.sub(r'\.lora_([AB])\.weight$', r'.lora_\1.default.weight', k) not in actual]
        if missing:
            raise RuntimeError(f'PEFT adapter keys did not match model parameters: {missing[:5]}')
        print(f'Loaded PEFT adapter, verified {len(exported)} LoRA parameter names', flush=True)
    output = Path(a.output)
    if output.exists() or output.with_suffix('.summary.json').exists():
        raise FileExistsError(f'Evaluation output already exists: {output}')
    output.parent.mkdir(parents=True, exist_ok=True)
    correct = strict_correct = 0
    prompt_hash = hashlib.sha256()
    with output.open('w', encoding='utf-8') as f, torch.inference_mode():
        for pos, (_, r) in enumerate(rows.iterrows(), 1):
            prompt = _as_prompt(r['prompt'])
            prompt_serial = json.dumps(prompt, ensure_ascii=False, sort_keys=True)
            prompt_hash.update(prompt_serial.encode('utf-8'))
            text = tokenizer.apply_chat_template(prompt, tokenize=False, add_generation_prompt=True)
            encoded = tokenizer(text, return_tensors='pt', add_special_tokens=False)
            encoded = {k: v.to('cuda:0') for k, v in encoded.items()}
            generated = model.generate(
                **encoded, max_new_tokens=a.max_new_tokens, do_sample=False,
                pad_token_id=tokenizer.eos_token_id, use_cache=True,
            )
            response = tokenizer.decode(generated[0, encoded['input_ids'].shape[1]:], skip_special_tokens=True)
            gold = str(r['reward_model']['ground_truth'])
            hit = bool(compute_score('openai/gsm8k', response, gold))
            strict_hit = bool(compute_strict_score(response, gold))
            correct += int(hit)
            strict_correct += int(strict_hit)
            extra = r['extra_info']
            item = {
                'index': int(extra['index']), 'question': str(extra['question']),
                'ground_truth': gold, 'prompt': prompt,
                'prediction': str(extract_answer(response)) if extract_answer(response) is not None else None,
                'strict_prediction': str(extract_strict_answer(response)) if extract_strict_answer(response) is not None else None,
                'correct': hit, 'strict_correct': strict_hit,
                'generated': response, 'max_new_tokens': a.max_new_tokens,
                'reward_version': 'final_answer_v2',
            }
            f.write(json.dumps(item, ensure_ascii=False) + '\n')
            if not a.quiet and pos % 10 == 0:
                print(f'{pos}/{len(rows)} flexible={correct/pos:.3f} strict={strict_correct/pos:.3f}', flush=True)
    summary = {
        'model': model_path, 'split': a.split, 'n': len(rows),
        'correct': correct, 'accuracy': correct / len(rows),
        'strict_correct': strict_correct, 'strict_accuracy': strict_correct / len(rows),
        'max_new_tokens': a.max_new_tokens, 'do_sample': False, 'seed': a.seed,
        'prompt_set_sha256': prompt_hash.hexdigest(), 'reward_version': 'final_answer_v2',
        'data_path': str(path),
    }
    if adapter_path is not None:
        summary['adapter'] = str(adapter_path)
    output.with_suffix('.summary.json').write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding='utf-8')
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return summary


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--model', required=True)
    p.add_argument('--adapter', help='Exported PEFT adapter directory (omit for baseline)')
    p.add_argument('--split', choices=['val', 'test'], default='val')
    p.add_argument('--prepared-dir', default='/root/autodl-tmp/verl-a100/data_v3_strict')
    p.add_argument('--samples', type=int, default=0, help='0 = all')
    p.add_argument('--max-new-tokens', type=int, default=512)
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--output', required=True)
    p.add_argument('--allow-test', action='store_true', help='Explicit opt-in for final official test')
    p.add_argument('--quiet', action='store_true')
    run(p.parse_args())

if __name__ == '__main__':
    main()
