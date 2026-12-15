"""Download Qwen models using ModelScope on mainland China servers.
Requires: python -m pip install modelscope -i https://mirrors.aliyun.com/pypi/simple
"""
from __future__ import annotations
import argparse
from pathlib import Path


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--model', choices=['Qwen2.5-0.5B-Instruct', 'Qwen2.5-1.5B-Instruct', 'Qwen2.5-3B-Instruct'], default='Qwen2.5-0.5B-Instruct')
    p.add_argument('--dest', type=Path, default=Path('/root/autodl-tmp/verl-a100/models'))
    args=p.parse_args()
    try:
        from modelscope import snapshot_download
    except ImportError as exc:
        raise SystemExit('Install modelscope: python3 -m pip install modelscope -i https://mirrors.aliyun.com/pypi/simple') from exc
    dest=args.dest / args.model
    dest.mkdir(parents=True, exist_ok=True)
    print('Downloading',args.model, 'to',dest)
    snapshot_download('Qwen/'+args.model, local_dir=str(dest))
    if not (dest/'config.json').exists():
        raise SystemExit('Model download did not produce config.json; check ModelScope log')
    print('Model ready:',dest)

if __name__=='__main__': main()
