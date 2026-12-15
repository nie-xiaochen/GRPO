#!/usr/bin/env python3
"""Compact console progress view: full detailed log stays on disk.

Usage: python3 scripts/progress.py /root/.../logs/verl_ppo_smoke_v2.log --follow
"""
from __future__ import annotations
import argparse
import re
import time
from pathlib import Path

KEYS = (
    'step', 'training/global_step', 'actor/loss', 'actor/pg_loss',
    'critic/loss', 'critic/rewards/mean', 'critic/score/mean',
    'val-aux/openai/gsm8k/acc/mean@1',
    'val-aux/openai/gsm8k/reward/mean@1',
)
PAT = re.compile(r'(?:^|\s-\s)([A-Za-z][\w/\-@]*):([^\s]+)')


def compact(line):
    vals = dict(PAT.findall(line))
    if 'step' not in vals:
        head = re.search(r'(?<![\w/])step:([0-9]+)', line)
        if head:
            vals['step'] = head.group(1)
    selected = [(key, vals[key]) for key in KEYS if key in vals]
    if selected:
        return '  '.join(f'{k}={v[:20]}' for k, v in selected)
    if 'Final validation metrics:' in line:
        return line.strip()[-220:]
    if any(tag in line for tag in ('Traceback (most recent call last)', 'RayTaskError(',
                                   'OutOfMemoryError', 'CUDA out of memory', 'Saving checkpoint',
                                   'DataLoader worker (', 'RuntimeError:', 'ImportError:', 'ValueError:')):
        return line.strip()[-220:]
    return None


def view(path: Path, follow=False, last=30):
    if not path.exists():
        raise FileNotFoundError(path)
    if not follow:
        lines = path.read_text(encoding='utf-8', errors='replace').splitlines()
        selected = [x for line in lines if (x := compact(line))]
        for line in selected[-last:]:
            print(line)
        return
    # Show a small snapshot of already logged metrics, then stream only new ones.
    recent = [x for line in path.read_text(encoding='utf-8', errors='replace').splitlines() if (x := compact(line))]
    for item in recent[-min(last, 8):]:
        print(item, flush=True)
    with path.open(encoding='utf-8', errors='replace') as f:
        f.seek(0, 2)
        while True:
            line = f.readline()
            if not line:
                time.sleep(0.5)
                continue
            formatted = compact(line)
            if formatted:
                print(formatted, flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('log', type=Path)
    p.add_argument('--follow', action='store_true')
    p.add_argument('--last', type=int, default=30)
    a=p.parse_args()
    view(a.log, a.follow, a.last)

if __name__ == '__main__':
    main()
