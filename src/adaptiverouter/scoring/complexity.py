"""Lightweight structural query-complexity features for OOV-safe scoring and fast-path gating."""

from __future__ import annotations

import re

import numpy as np

_MATH_TOKENS = (
    "solve",
    "equation",
    "integral",
    "derivative",
    "probability",
    "remainder",
    "modulo",
    "polynomial",
    "matrix",
    "determinant",
    "factorial",
    "prime",
    "recurrence",
    "triangle",
    "hypotenuse",
    "binomial",
    "permutation",
    "permutations",
    "geometric series",
    "divisor",
    "divisors",
    "logarithm",
    "log base",
    "positive odd",
    "profit",
    "percent",
    "%",
    "$",
)
_CODE_TOKENS = (
    "python",
    "function",
    "def ",
    "algorithm",
    "complexity",
    "big-o",
    "sql",
    "regex",
    "regular expression",
    "hash table",
    "quicksort",
    "mergesort",
    "linked list",
    "binary search",
    "recursion",
    "asyncio",
    "assert ",
    "git ",
    "```",
)
_LOGIC_TOKENS = (
    "syllogism",
    "implies",
    "knights",
    "knaves",
    "deduce",
    "contradiction",
    "fallacy",
    "contrapositive",
    "de morgan",
    "truth table",
    "if and only if",
    "puzzle",
    "sequence",
    "tournament",
    "paradox",
    "necessarily",
    "sit in a row",
)
_SCIENCE_TOKENS = (
    "mitochondria",
    "enzyme",
    "dna",
    "rna",
    "protein",
    "antibody",
    "immunoglobulin",
    "chloroplast",
    "photosynthesis",
    "neuron",
    "mitosis",
    "chromatid",
    "hormone",
    "organelle",
    "pharmacology",
    "glycolysis",
    "polypeptide",
    "telomerase",
    "mendelian",
    "ventricle",
    "atp",
    "kinetics",
    "vaccine",
    "choices:",
    "astronomer",
    "earthquake",
)
_PASSAGE_TOKENS = (
    "passage:",
    "excerpt:",
    "context:",
    "paragraph:",
    "according to",
)
_MULTISTEP_TOKENS = (
    "explain",
    "compare",
    "prove",
    "step by step",
    "implement",
    "debug",
    "derive",
    "compute",
    "calculate",
    "write a",
    "determine whether",
    "evaluate",
    "identify",
    "find the",
)

_SIMPLE_ARITH_RE = re.compile(r"^\s*what\s+is\s+\d+\s*[\+\-\*/x×]\s*\d+\s*\??\s*$", flags=re.I)


def extract_structural_features(query: str) -> np.ndarray:
    """Return an 8-dim structural feature vector in [0, 1] resilient to TF-IDF OOV."""
    lower = query.lower().strip()
    words = re.findall(r"[a-z0-9_]+", lower)
    n_words = len(words)
    sentences = [s for s in re.split(r"[.!?\n]+", query) if s.strip()]

    len_norm = min(n_words / 75.0, 1.0)
    math_hits = sum(1 for tok in _MATH_TOKENS if tok in lower)
    has_advanced_math_sym = bool(re.search(r"[\^]|\\frac|\\int|\b[a-z]\s*\^\s*\d|\bd/dx", lower))
    math_score = min((math_hits + (2 if has_advanced_math_sym else 0)) / 2.0, 1.0)

    code_hits = sum(1 for tok in _CODE_TOKENS if tok in lower)
    code_score = min(code_hits / 1.5, 1.0)

    logic_hits = sum(1 for tok in _LOGIC_TOKENS if tok in lower)
    logic_score = min(logic_hits / 1.5, 1.0)

    science_hits = sum(1 for tok in _SCIENCE_TOKENS if tok in lower)
    science_score = min(science_hits / 1.5, 1.0)

    passage_hits = sum(1 for tok in _PASSAGE_TOKENS if tok in lower)
    passage_score = min(passage_hits / 1.0, 1.0)

    multi_hits = sum(1 for tok in _MULTISTEP_TOKENS if tok in lower)
    multi_score = min(((len(sentences) >= 3) + multi_hits) / 2.0, 1.0)

    is_simple_arith = bool(_SIMPLE_ARITH_RE.match(query))
    no_hard_domain = (
        math_score == 0.0
        and code_score == 0.0
        and logic_score == 0.0
        and science_score == 0.0
        and passage_score == 0.0
        and multi_score == 0.0
    )
    is_simple = (
        1.0
        if (is_simple_arith or (n_words <= 14 and len(sentences) <= 1 and no_hard_domain))
        else 0.0
    )

    return np.asarray(
        [
            len_norm,
            math_score,
            code_score,
            logic_score,
            science_score,
            passage_score,
            multi_score,
            is_simple,
        ],
        dtype=np.float64,
    )


def estimate_query_complexity(query: str) -> float:
    """Return a transparent scalar complexity score in [0, 1].

    ~0.10–0.22 for simple factual/arithmetic queries;
    ~0.26–0.38 for straightforward reading QA passages;
    ~0.45–0.95 for multi-step math, coding, formal logic, or technical science prompts.
    """
    f = extract_structural_features(query)
    len_norm, math_s, code_s, logic_s, sci_s, passage_s, multi_s, is_simple = f
    if is_simple > 0.5:
        return round(float(0.10 + 0.12 * len_norm), 4)
    domain_peak = max(math_s, code_s, logic_s, sci_s)
    if domain_peak > 0.0:
        raw = 0.35 + 0.35 * domain_peak + 0.18 * multi_s + 0.12 * len_norm
    elif passage_s > 0.0:
        raw = 0.26 + 0.15 * len_norm + 0.10 * multi_s
    else:
        raw = 0.28 + 0.30 * multi_s + 0.25 * len_norm
    return round(float(max(0.05, min(1.0, raw))), 4)
