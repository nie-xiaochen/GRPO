#!/usr/bin/env python3
"""Idempotent targeted veRL v0.9.1 hotfix: value-head loads use SDPA.

Known v0.9.1 load_valuehead_model hard-codes flash_attention_2 twice even when
critic.model.override_config.attn_implementation=sdpa is set. This script
patches only the function and saves an original backup. No global replace.
"""
from __future__ import annotations
import argparse
import ast
from pathlib import Path


def target(repo: Path) -> Path:
    return repo / 'verl' / 'utils' / 'model.py'


def find_range(source: str):
    tree = ast.parse(source)
    nodes = [n for n in tree.body if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)) and n.name == 'load_valuehead_model']
    if len(nodes) != 1:
        raise ValueError('Expected one top-level load_valuehead_model in veRL 0.9.1')
    lines = source.splitlines(keepends=True)
    node = nodes[0]
    # one-indexed source line ranges, stop before the following function
    start = sum(map(len, lines[:node.lineno - 1]))
    end = sum(map(len, lines[:node.end_lineno]))
    return start, end


def patch(repo: Path, mode: str) -> str:
    path = target(repo)
    if not path.is_file():
        raise FileNotFoundError(path)
    backup = path.with_suffix('.py.a100_v2_original.bak')
    if mode == 'restore':
        if not backup.is_file():
            raise FileNotFoundError(f'Backup not present: {backup}')
        text = backup.read_text()
        compile(text, str(path), 'exec')
        path.write_text(text)
        return 'Restored original veRL model.py from backup'
    source = path.read_text()
    start, end = find_range(source)
    part = source[start:end]
    old, new = 'attn_implementation="flash_attention_2"', 'attn_implementation="sdpa"'
    nold, nnew = part.count(old), part.count(new)
    if nold == 0 and nnew == 2:
        return 'Critic value-head already uses SDPA in both branches'
    if nold != 2 or nnew != 0:
        raise ValueError(f'Unexpected veRL value-head source: flash_attention_2={nold}, sdpa={nnew}; do not patch blindly')
    if mode == 'check':
        raise ValueError('Critic value-head still hardcodes flash_attention_2; apply --apply')
    patched = source[:start] + part.replace(old, new) + source[end:]
    compile(patched, str(path), 'exec')
    if not backup.exists():
        backup.write_text(source)
    path.write_text(patched)
    return f'Patched two value-head attention overrides; original backup: {backup}'


def main():
    p=argparse.ArgumentParser(description=__doc__)
    g=p.add_mutually_exclusive_group(required=True)
    g.add_argument('--check', action='store_true')
    g.add_argument('--apply', action='store_true')
    g.add_argument('--restore', action='store_true')
    p.add_argument('--repo', type=Path, default=Path('/root/autodl-tmp/verl-a100/verl'))
    a=p.parse_args()
    mode = 'restore' if a.restore else 'apply' if a.apply else 'check'
    try:
        print(patch(a.repo, mode))
    except (OSError, ValueError, SyntaxError) as e:
        raise SystemExit(f'SDPA patch {mode} FAILED: {e}') from e

if __name__ == '__main__':
    main()
