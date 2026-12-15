"""Paired base/PPO/GRPO evaluation with identical questions, prompts, and metric.

Usage: python3 src/compare_evals.py base_val.jsonl ppo_val.jsonl
       python3 src/compare_evals.py base_val.jsonl ppo_val.jsonl --metric strict_correct
"""
from __future__ import annotations
import argparse
import json
import math
from pathlib import Path


def load(path: str | Path):
    data={}
    for n, line in enumerate(Path(path).read_text(encoding='utf-8').splitlines(), 1):
        if not line.strip(): continue
        r=json.loads(line)
        if not all(k in r for k in ('index','question','ground_truth','correct')):
            raise ValueError(f'{path}:{n} missing index/question/ground_truth/correct')
        idx=int(r['index'])
        if idx in data:
            raise ValueError(f'{path}: duplicate index={idx}')
        data[idx]=r
    if not data:
        raise ValueError(f'{path}: empty evaluation file')
    return data


def exact_mcnemar_p(up: int, down: int) -> float:
    n=up+down
    if n==0: return 1.0
    k=min(up,down)
    logs=[math.lgamma(n+1)-math.lgamma(i+1)-math.lgamma(n-i+1)-n*math.log(2) for i in range(k+1)]
    m=max(logs)
    return min(1.0, 2*math.exp(m)*sum(math.exp(v-m) for v in logs))


def compare(base_path, trained_path, metric='correct'):
    if metric not in ('correct','strict_correct'):
        raise ValueError('metric must be correct or strict_correct')
    base, trained=load(base_path), load(trained_path)
    if base.keys()!=trained.keys():
        raise ValueError('Question indices differ; cannot make paired comparison')
    for idx in base:
        b, t=base[idx],trained[idx]
        for key in ('question', 'ground_truth', 'prompt', 'max_new_tokens', 'reward_version'):
            if key in b or key in t:
                if b.get(key)!=t.get(key):
                    raise ValueError(f'Unfair comparison: mismatched {key} at sample {idx}')
        if metric not in b or metric not in t:
            raise ValueError(f'No {metric} field on sample {idx}')
    n=len(base)
    bcorrect=sum(bool(r[metric]) for r in base.values())
    tcorrect=sum(bool(r[metric]) for r in trained.values())
    up=sum(not base[i][metric] and trained[i][metric] for i in base)
    down=sum(base[i][metric] and not trained[i][metric] for i in base)
    return {'metric':metric,'n':n, 'base_correct':bcorrect,'trained_correct':tcorrect,
            'base_accuracy':bcorrect/n, 'trained_accuracy':tcorrect/n,
            'delta_percentage_points':100*(tcorrect-bcorrect)/n,
            'wrong_to_right':up, 'right_to_wrong':down,
            'mcnemar_two_sided_exact_p':exact_mcnemar_p(up,down)}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('base'); p.add_argument('trained')
    p.add_argument('--metric', choices=['correct','strict_correct'],default='correct')
    a=p.parse_args()
    print(json.dumps(compare(a.base,a.trained,a.metric),indent=2,ensure_ascii=False))

if __name__=='__main__': main()
