"""Conservative GSM8K answer scoring for veRL v0.9.1.

Prefer a final #### numeric answer. As a pragmatic fallback for small models,
recognize a final boxed number, a final bold number, or an unambiguous final
concluding sentence containing just one number. Never execute model text.

Not the official strict GSM8K metric; log BOTH strict and flexible accuracy
for fair comparisons. The function accepts veRL's reward call signature.
"""
from __future__ import annotations
import re
from decimal import Decimal, InvalidOperation

NUMBER = r'[+-]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?'
_FULL = re.compile(rf'^\s*({NUMBER})\s*$')
_STRICT = re.compile(rf'####\s*({NUMBER})\s*$')
_BOXED = re.compile(rf'\\boxed\{{\s*\$?\s*({NUMBER})\s*\}}')
_BOLD = re.compile(rf'\*\*\s*\$?\s*({NUMBER})\s*\*\*')
_CONCLUSION = re.compile(
    r'(?i)^(?:so\s*[,!:;-]\s*|thus\s*[,!:;-]\s*|therefore\s*[,!:;-]\s*|'
    r'hence\s*[,!:;-]\s*|(?:the\s+)?(?:final\s+)?answer\s*(?:is\s+|:\s*))'
)
_FIGURES = re.compile(rf'(?<![\w])\$?({NUMBER})(?![\d])')


def normalize_number(s: str) -> Decimal | None:
    if not isinstance(s, str):
        return None
    match = _FULL.fullmatch(s)
    if not match:
        return None
    try:
        n = Decimal(match.group(1).replace(',', ''))
        return n if n.is_finite() else None
    except InvalidOperation:
        return None


def extract_strict_answer(s: str) -> Decimal | None:
    if not isinstance(s, str):
        return None
    match = _STRICT.search(s.strip())
    return normalize_number(match.group(1)) if match else None


def extract_answer(s: str) -> Decimal | None:
    if not isinstance(s, str):
        return None
    s = s.strip()
    pred = extract_strict_answer(s)
    if pred is not None:
        return pred
    # Explicit final box: accept harmless LaTeX punctuation after the closing brace.
    boxed = list(_BOXED.finditer(s))
    if boxed and not re.search(r'[A-Za-z\d]', s[boxed[-1].end():]):
        return normalize_number(boxed[-1].group(1))
    bold = list(_BOLD.finditer(s))
    if bold and not re.search(r'[A-Za-z\d]', s[bold[-1].end():]):
        return normalize_number(bold[-1].group(1))
    last = s.splitlines()[-1].strip() if s else ''
    if _CONCLUSION.match(last):
        numbers = _FIGURES.findall(last)
        if len(numbers) == 1:
            return normalize_number(numbers[0])
    return None


def compute_strict_score(solution_str: str, ground_truth: str) -> float:
    pred, gold = extract_strict_answer(solution_str), normalize_number(str(ground_truth))
    return float(pred is not None and gold is not None and pred == gold)


def compute_score(data_source: str, solution_str: str, ground_truth: str, extra_info=None, **kwargs) -> float:
    """veRL reward callback; no grade inflation for format alone or partial arithmetic."""
    pred, gold = extract_answer(solution_str), normalize_number(str(ground_truth))
    return float(pred is not None and gold is not None and pred == gold)
