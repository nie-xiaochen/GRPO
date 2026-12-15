#!/usr/bin/env python3
"""Rescore already generated JSONL without GPU. Includes strict and flexible accuracy."""
from __future__ import annotations
import argparse
import json
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from rewards import compute_score, compute_strict_score, extract_answer


def audit(path: Path):
    rows = [json.loads(line) for line in path.read_text(encoding='utf-8').splitlines() if line.strip()]
    if not rows:
        raise ValueError('Empty saved JSONL')
    good = strict_good = 0
    for i, r in enumerate(rows, 1):
        text = r.get('generated', '')
        gold = str(r['ground_truth'])
        score = int(compute_score('openai/gsm8k', text, gold))
        strict = int(compute_strict_score(text, gold))
        good += score; strict_good += strict
        extracted = extract_answer(text)
        print(f'{i}: gold={gold}, parsed={extracted}, flexible={score}, strict={strict}')
    print(f'Total flexible={good}/{len(rows)} ({good/len(rows):.1%})  strict={strict_good}/{len(rows)} ({strict_good/len(rows):.1%})')

if __name__ == '__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('jsonl', type=Path)
    audit(p.parse_args().jsonl)
