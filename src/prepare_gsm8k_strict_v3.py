"""Reproducible GSM8K JSONL -> veRL Parquet with fixed train/val/test isolation.

Data only come from local original GSM8K JSONL (7473 train, 1319 test).
Prepare the V3 few-shot prompt and fixed validation split.
"""
from __future__ import annotations
import argparse
import hashlib
import json
import random
from pathlib import Path

INSTRUCTION = (
    "Follow the format in this worked example exactly.\n"
    "Example question: Sara has 6 pencils and buys 4 more. How many pencils does she have?\n"
    "Example answer:\n"
    "6 + 4 = 10.\n"
    "#### 10\n\n"
    "Now solve the new question with short calculation steps.\n"
    "Your very last line must be #### followed by the final numeric answer.\n"
    "Never use #### as a heading. Never write any text after the #### answer line."
)
PROMPT_VERSION = 'gsm8k_a100_v3_fewshot_strict'

def read_jsonl(path: Path):
    if not path.is_file():
        raise FileNotFoundError(f'Missing GSM8K input: {path}')
    rows = []
    for n, line in enumerate(path.read_text(encoding='utf-8').splitlines(), 1):
        if not line.strip():
            continue
        try:
            r = json.loads(line)
        except ValueError as e:
            raise ValueError(f'{path}:{n} invalid JSON') from e
        if not isinstance(r, dict) or not all(isinstance(r.get(k), str) for k in ('question', 'answer')):
            raise ValueError(f'{path}:{n}: expected question/answer strings')
        rows.append(r)
    return rows


def get_gold(answer: str) -> str:
    from rewards import extract_strict_answer
    parsed = extract_strict_answer(answer)
    if parsed is None:
        raise ValueError(f'GSM8K reference lacks #### number: {answer[-120:]}')
    return str(parsed)


def to_record(raw: dict, split: str, index: int) -> dict:
    question = raw['question'].strip()
    return {
        'data_source': 'openai/gsm8k',
        'prompt': [{'role': 'user', 'content': f'{INSTRUCTION}\n\nQuestion: {question}\nAnswer:\n'}],
        'ability': 'math',
        'reward_model': {'style': 'rule', 'ground_truth': get_gold(raw['answer'])},
        'extra_info': {
            'split': split, 'index': index, 'question': raw['question'],
            'answer': raw['answer'], 'prompt_version': PROMPT_VERSION,
        },
    }


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()


def prepare(source: Path, output: Path, val_size=500, seed=42, reuse_manifest: Path | None = None):
    import pandas as pd
    tr_path, te_path = source / 'train.jsonl', source / 'test.jsonl'
    train, test = read_jsonl(tr_path), read_jsonl(te_path)
    if (len(train), len(test)) != (7473, 1319):
        raise ValueError(f'Unexpected GSM8K sizes: train={len(train)}, test={len(test)}')
    if not 0 < val_size < len(train):
        raise ValueError('val_size must be within training set')
    sha_tr, sha_te = _sha256_file(tr_path), _sha256_file(te_path)
    if reuse_manifest:
        old = json.loads(reuse_manifest.read_text(encoding='utf-8'))
        val_ids = old['validation_indices']
        train_ids = old['train_indices']
        if len(val_ids) != val_size or len(set(val_ids)) != val_size or sorted(train_ids + val_ids) != list(range(len(train))):
            raise ValueError('Existing manifest has invalid training / validation partition')
        if 'train_sha256' in old and old['train_sha256'] != sha_tr:
            raise ValueError('Original training JSONL differs from saved partition; refusing to reuse')
        if 'test_sha256' in old and old['test_sha256'] != sha_te:
            raise ValueError('Original test JSONL differs from saved partition')
        print(f'Reused validation indices from {reuse_manifest}')
    else:
        ids = list(range(len(train)))
        random.Random(seed).shuffle(ids)
        val_ids, train_ids = ids[:val_size], ids[val_size:]
    if any((output / name).exists() for name in (
        "train.parquet", "val.parquet", "test.parquet", "split_manifest.json", "validation.jsonl"
    )):
        raise FileExistsError(f"Prepared data already exists: {output}")
    output.mkdir(parents=True, exist_ok=True)
    # Build complete files under temporary names and publish atomically when complete.
    for split, ids, rows in (
        ('train', train_ids, train), ('val', val_ids, train),
        ('test', list(range(len(test))), test),
    ):
        dest = output / f'{split}.parquet'
        tmp = dest.with_suffix('.parquet.tmp')
        df = pd.DataFrame([to_record(rows[i], split, i) for i in ids])
        df.to_parquet(tmp, engine='pyarrow', index=False)
        tmp.replace(dest)
        print(f'{split}: {len(df)} rows -> {dest}')
    val_jsonl = output / 'validation.jsonl'
    with val_jsonl.open('w', encoding='utf-8') as out:
        for i in val_ids:
            out.write(json.dumps(train[i], ensure_ascii=False) + '\n')
    manifest = {
        'seed': seed, 'validation_size': len(val_ids), 'training_size': len(train_ids),
        'test_size': len(test), 'train_indices': train_ids, 'validation_indices': val_ids,
        'train_sha256': sha_tr, 'test_sha256': sha_te, 'prompt_version': PROMPT_VERSION,
        'instruction': INSTRUCTION, 'source': str(source.resolve()),
    }
    (output / 'split_manifest.json').write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding='utf-8')
    return manifest


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source', type=Path, default=Path('/root/autodl-tmp/grpo-qwen3-8b/data'))
    p.add_argument('--output', type=Path, default=Path('/root/autodl-tmp/verl-a100/data_v3_strict'))
    p.add_argument('--val-size', type=int, default=500)
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--reuse-manifest', type=Path, help='Reuse original split indices exactly')
    a = p.parse_args()
    prepare(a.source, a.output, a.val_size, a.seed, a.reuse_manifest)

if __name__ == '__main__':
    main()
