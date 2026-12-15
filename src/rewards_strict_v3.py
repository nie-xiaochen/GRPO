"""Optional strict reward for GSM8K V3. Exactly match a trailing #### <number>.

Uses same strict extractor semantics as the existing V2 project; no format-only reward.
Switch using REWARD_MODE=strict. Keep flexible as the smoke-test default.
"""
from __future__ import annotations
import re
from decimal import Decimal, InvalidOperation

_NUMBER = r'[+-]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?'
_LAST = re.compile(rf'####\s*({_NUMBER})\s*$')
_FULL = re.compile(rf'\s*({_NUMBER})\s*')


def _decimal(value):
    if not isinstance(value, str):
        return None
    m = _FULL.fullmatch(value)
    if not m:
        return None
    try:
        d = Decimal(m.group(1).replace(',', ''))
        return d if d.is_finite() else None
    except InvalidOperation:
        return None


def compute_score(data_source: str, solution_str: str, ground_truth: str, extra_info=None, **kwargs) -> float:
    if not isinstance(solution_str, str):
        return 0.0
    m = _LAST.search(solution_str.strip())
    predicted = _decimal(m.group(1)) if m else None
    truth = _decimal(str(ground_truth))
    return float(predicted is not None and truth is not None and predicted == truth)
