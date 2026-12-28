"""Canonical answer extraction and multi-agent consensus scoring.

Provides lightweight, zero-LLM-cost agreement measurement across parallel proposer
outputs to guard against overconfident/saturated self_score=1.00 failures.
For Python coding queries with inline assertions or doctests, clusters solutions by
isolated functional equivalence rather than brittle AST string equality.
"""

from __future__ import annotations

import ast
import hashlib
import json
import re
import subprocess
import sys
from collections.abc import Sequence
from dataclasses import dataclass, field
from difflib import SequenceMatcher
from typing import Any

from adaptiverouter.types import ProposerOutput

_THINK_RE = re.compile(r"<think>.*?</think>", flags=re.S | re.I)
_FINAL_RE = re.compile(r"(?:final\s+answer|answer)\s*[:\-]\s*(.+)", flags=re.I)
_CODE_FENCE_RE = re.compile(r"```(?:python)?\s*(.*?)```", flags=re.S | re.I)
_MCQ_RE = re.compile(r"^\s*(?:option\s+)?\(?([A-Ja-j])\)?(?:[\.\):]\s+.*)?$", flags=re.I)
_NUMBER_RE = re.compile(r"^[+-]?\d+(?:\.\d+)?(?:/\d+)?$")
_BACKTICK_ASSERT_RE = re.compile(r"`(assert\s+[^`]+)`")
_LINE_ASSERT_RE = re.compile(r"^\s*(assert\s+.+)$", flags=re.M)
_DOCTEST_RE = re.compile(r"^\s*>>>\s*(.+?)\n\s*([^\n>]+)", flags=re.M)

# Subprocess harness that executes candidate functions in isolated namespaces with
# per-candidate SIGALRM timeouts and returns normalized behavioral signatures.
_CODE_EQUIV_RUNNER = r"""
import copy
import json
import math
import signal
import sys

def _norm(val):
    if isinstance(val, bool):
        return ("bool", val)
    if isinstance(val, int):
        return ("num", str(val))
    if isinstance(val, float):
        if math.isnan(val) or math.isinf(val):
            return ("float_special", str(val))
        if val.is_integer():
            return ("num", str(int(val)))
        return ("num", f"{val:.9g}")
    if isinstance(val, str):
        return ("str", val)
    if val is None:
        return ("none", None)
    if isinstance(val, list):
        return ("list", [_norm(x) for x in val])
    if isinstance(val, tuple):
        return ("tuple", [_norm(x) for x in val])
    if isinstance(val, set):
        return ("set", sorted((_norm(x) for x in val), key=repr))
    if isinstance(val, dict):
        return ("dict", sorted(((_norm(k), _norm(v)) for k, v in val.items()), key=repr))
    return ("repr", repr(val))

def _alarm_handler(signum, frame):
    raise TimeoutError("candidate_timeout")

payload = json.loads(sys.stdin.read())
candidates = payload["candidates"]
assertions = payload["assertions"]
probes = payload["probes"]

has_alarm = hasattr(signal, "SIGALRM")
if has_alarm:
    signal.signal(signal.SIGALRM, _alarm_handler)

results = []
for code in candidates:
    ns = {}
    try:
        if has_alarm:
            signal.alarm(1)
        exec(compile(code, "<candidate>", "exec"), ns, ns)
        for stmt in assertions:
            exec(compile(stmt, "<assert>", "exec"), ns, ns)
        sig = []
        ok_calls = 0
        for fn_name, args in probes:
            fn = ns.get(fn_name)
            if not callable(fn):
                sig.append(("NO_FN", fn_name))
                continue
            try:
                out = fn(*copy.deepcopy(args))
                sig.append(("OK", _norm(out)))
                ok_calls += 1
            except Exception as exc:
                sig.append(("ERR", type(exc).__name__))
        if has_alarm:
            signal.alarm(0)
        results.append({"ok": True, "ok_calls": ok_calls, "sig": sig})
    except Exception as exc:
        if has_alarm:
            signal.alarm(0)
        results.append({"ok": False, "reason": type(exc).__name__})

sys.stdout.write(json.dumps(results))
"""


@dataclass(frozen=True)
class AgreementSummary:
    """Consensus summary over a layer's proposer outputs."""

    num_valid: int
    agreement_ratio: float
    is_unanimous: bool
    plurality_count: int
    plurality_answer: str
    plurality_model_ids: list[str] = field(default_factory=list)
    canonical_answers: dict[str, str] = field(default_factory=dict)


def extract_last_boxed(text: str) -> str | None:
    """Extract the last balanced ``\\boxed{...}`` expression (supporting nested braces)."""
    idx = text.rfind(r"\boxed{")
    if idx == -1:
        return None
    start = idx + len(r"\boxed{")
    depth = 1
    pos = start
    while pos < len(text) and depth > 0:
        ch = text[pos]
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
        pos += 1
    if depth != 0:
        return None
    return text[start : pos - 1].strip()


def _normalize_number_token(text: str) -> str | None:
    cleaned = text.strip().replace(",", "").replace("$", "").rstrip(".!?;:")
    # Handle forms like "x = 7" or "f'(2) = 43"
    if "=" in cleaned:
        cleaned = cleaned.split("=")[-1].strip()
    cleaned = cleaned.strip("$").strip()
    # Normalize simple LaTeX fractions like \frac{1}{36} or \dfrac{-3}{4}
    frac = re.fullmatch(r"\\(?:d|t)?frac\{([+-]?\d+)\}\{([+-]?\d+)\}", cleaned)
    if frac:
        cleaned = f"{frac.group(1)}/{frac.group(2)}"
    if _NUMBER_RE.fullmatch(cleaned):
        if "." in cleaned and "/" not in cleaned:
            try:
                fval = float(cleaned)
                if fval.is_integer():
                    return str(int(fval))
                return f"{fval:g}"
            except ValueError:
                return cleaned
        return cleaned
    return None


def extract_python_snippet(text: str) -> str | None:
    """Extract the primary Python function snippet from a model response."""
    blocks = [m.strip() for m in _CODE_FENCE_RE.findall(text) if m.strip()]
    for blk in blocks:
        if "def " in blk:
            return blk
    if blocks:
        candidate = blocks[0]
        if "def " in candidate:
            return candidate
    stripped = re.sub(r"^\s*final\s+answer\s*[:\-]\s*", "", text, flags=re.I).strip()
    if "def " in stripped:
        # Trim leading prose lines before the first import/def/from/@ statement.
        lines = stripped.splitlines()
        start_idx = 0
        for i, ln in enumerate(lines):
            s = ln.lstrip()
            if s.startswith(("def ", "import ", "from ", "@", "class ")):
                start_idx = i
                break
        return "\n".join(lines[start_idx:]).strip()
    return None


def _strip_docstrings(tree: ast.AST) -> ast.AST:
    """Remove module/function/class docstrings so docstring differences do not break AST match."""
    for node in ast.walk(tree):
        if (
            isinstance(node, (ast.Module, ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))
            and node.body
            and isinstance(node.body[0], ast.Expr)
            and isinstance(node.body[0].value, ast.Constant)
            and isinstance(node.body[0].value.value, str)
        ):
            node.body = node.body[1:] or [ast.Pass()]
    return tree


def _normalize_python_code(text: str) -> str | None:
    code = extract_python_snippet(text)
    if code is None:
        return None
    try:
        tree = _strip_docstrings(ast.parse(code))
        return "ast:" + ast.dump(tree, annotate_fields=False, include_attributes=False)
    except SyntaxError:
        return "code:" + re.sub(r"\s+", " ", code).strip()


def _mutate_arg_value(val: Any, variant: int) -> Any:
    """Synthesize a deterministic type-matched edge probe argument from an example literal."""
    if isinstance(val, bool):
        return not val if variant == 0 else val
    if isinstance(val, int):
        deltas = [1, -1, 2]
        out = val + deltas[variant % len(deltas)]
        return out if out != 0 else val + 3
    if isinstance(val, float):
        factors = [0.5, 2.0, 1.5]
        return round(val * factors[variant % len(factors)], 4)
    if isinstance(val, str):
        if len(val) == 1:
            return val if variant == 0 else ("a" if val != "a" else "b")
        if variant == 0:
            return val + val[:1]
        if variant == 1:
            return val[::-1]
        return ""
    if isinstance(val, list):
        if not val:
            return []
        if all(isinstance(r, list) and all(isinstance(x, (int, float)) for x in r) for r in val):
            if variant == 0:
                return list(reversed(val))
            if variant == 1:
                return [[3, 1], [1, 1], [2, 0]]
            return [[-2, 1], [0, 0]]
        if all(isinstance(x, (int, float)) for x in val):
            if variant == 0:
                return list(reversed(val))
            if variant == 1:
                return [x + 1 for x in val]
            return val[:1]
        return list(reversed(val)) if variant == 0 else val
    if isinstance(val, tuple):
        return tuple(_mutate_arg_value(list(val), variant))
    return val


def _extract_code_probes(query: str) -> tuple[list[str], list[tuple[str, list[Any]]]]:
    """Extract inline assertions, doctests, and deterministic type-matched probes from query."""
    if not query:
        return [], []

    raw_asserts: list[str] = []
    for m in _BACKTICK_ASSERT_RE.finditer(query):
        raw_asserts.append(m.group(1).strip())
    for m in _LINE_ASSERT_RE.finditer(query):
        stmt = m.group(1).strip().rstrip("`")
        if stmt.endswith(".") and not stmt.endswith(".."):
            stmt = stmt[:-1].strip()
        raw_asserts.append(stmt)

    # Also parse HumanEval-style doctests: ">>> func(args)\n    expected"
    for m in _DOCTEST_RE.finditer(query):
        call_expr = m.group(1).strip()
        expected_raw = m.group(2).strip()
        if not expected_raw or expected_raw.startswith(("...", ">>>")):
            continue
        try:
            ast.literal_eval(expected_raw)
            stmt = f"assert ({call_expr}) == ({expected_raw})"
            ast.parse(stmt)
            raw_asserts.append(stmt)
        except (SyntaxError, ValueError):
            continue

    assertions: list[str] = []
    seen_asserts: set[str] = set()
    for stmt in raw_asserts:
        if stmt in seen_asserts:
            continue
        try:
            parsed = ast.parse(stmt)
            if parsed.body and isinstance(parsed.body[0], ast.Assert):
                assertions.append(stmt)
                seen_asserts.add(stmt)
        except SyntaxError:
            continue

    probes: list[tuple[str, list[Any]]] = []
    seen_probes: set[str] = set()
    for stmt in assertions:
        try:
            tree = ast.parse(stmt)
        except SyntaxError:
            continue
        for node in ast.walk(tree):
            if (
                isinstance(node, ast.Call)
                and isinstance(node.func, ast.Name)
                and not node.keywords
                and node.args
            ):
                try:
                    lit_args = [ast.literal_eval(arg) for arg in node.args]
                except (ValueError, SyntaxError):
                    continue
                fn_name = node.func.id
                base_key = repr((fn_name, lit_args))
                if base_key not in seen_probes:
                    probes.append((fn_name, lit_args))
                    seen_probes.add(base_key)
                # Synthesize up to 3 type-matched mutation probes to catch hardcoded solutions.
                for variant in range(3):
                    mut_args = [_mutate_arg_value(a, variant) for a in lit_args]
                    mut_key = repr((fn_name, mut_args))
                    if mut_key not in seen_probes:
                        probes.append((fn_name, mut_args))
                        seen_probes.add(mut_key)
                break

    return assertions[:8], probes[:8]


def _evaluate_code_behavior_keys(
    code_by_model: dict[str, str],
    assertions: Sequence[str],
    probes: Sequence[tuple[str, list[Any]]],
    *,
    timeout_s: float = 2.5,
) -> dict[str, str] | None:
    """Run candidates in one isolated python3 -I subprocess and return behavioral canonical keys."""
    if not assertions and not probes:
        return None
    model_ids = list(code_by_model.keys())
    payload = {
        "candidates": [code_by_model[m] for m in model_ids],
        "assertions": list(assertions),
        "probes": [[fn, args] for fn, args in probes],
    }
    try:
        proc = subprocess.run(
            [sys.executable, "-I", "-c", _CODE_EQUIV_RUNNER],
            input=json.dumps(payload),
            capture_output=True,
            text=True,
            timeout=timeout_s,
            check=False,
        )
        if proc.returncode != 0 or not proc.stdout.strip():
            return None
        raw_results = json.loads(proc.stdout)
        if not isinstance(raw_results, list) or len(raw_results) != len(model_ids):
            return None
    except (subprocess.TimeoutExpired, OSError, json.JSONDecodeError):
        return None

    keys: dict[str, str] = {}
    for idx, (mid, res) in enumerate(zip(model_ids, raw_results, strict=True)):
        if res.get("ok") and (assertions or int(res.get("ok_calls", 0)) > 0):
            sig_blob = json.dumps(res.get("sig", []), sort_keys=True)
            digest = hashlib.sha256(sig_blob.encode("utf-8")).hexdigest()[:16]
            keys[mid] = f"code_exec:{digest}"
        else:
            reason = str(res.get("reason", "failed"))
            keys[mid] = f"code_fail:{idx}:{reason}"
    return keys


def extract_canonical_answer(text: str) -> str:
    """Normalize a proposer's answer into a canonical comparable representation."""
    cleaned = _THINK_RE.sub("", text).strip()
    if not cleaned:
        return ""

    # 1. Python code answers (e.g., MBPP / HumanEval): docstring-stripped AST normalization.
    code_norm = _normalize_python_code(cleaned)
    if code_norm is not None:
        return code_norm

    # 2. Explicit \boxed{...} or "Final Answer: ..." extraction.
    boxed = extract_last_boxed(cleaned)
    candidate = boxed if boxed else ""
    if not candidate:
        matches = list(_FINAL_RE.finditer(cleaned))
        if matches:
            candidate = matches[-1].group(1).strip().splitlines()[0].strip()
        else:
            # Take last non-empty line if short, otherwise full cleaned string.
            lines = [ln.strip() for ln in cleaned.splitlines() if ln.strip()]
            candidate = lines[-1] if lines and len(lines[-1]) <= 80 else cleaned

    candidate = candidate.strip("`*\"' ").rstrip(".!?;:")

    # 3. Numeric normalization.
    num = _normalize_number_token(candidate)
    if num is not None:
        return f"num:{num}"

    # 4. Multiple-choice option label normalization (A–J, supports ARC & MMLU-Pro).
    mcq = _MCQ_RE.match(candidate)
    if mcq and len(candidate) <= 64:
        return f"mcq:{mcq.group(1).upper()}"

    # 5. Normalized text fallback.
    norm = re.sub(r"\s+", " ", candidate.lower()).strip()
    return f"txt:{norm}"


def answers_equivalent(
    canon_a: str,
    canon_b: str,
    *,
    similarity_threshold: float = 0.78,
) -> bool:
    """Determine whether two canonicalized answers agree."""
    if not canon_a or not canon_b:
        return False
    if canon_a == canon_b:
        return True

    # Exact-only for numeric, MCQ labels, and behavioral code fingerprints.
    exact_prefixes = ("num:", "mcq:", "code_exec:", "code_fail:")
    if canon_a.startswith(exact_prefixes) or canon_b.startswith(exact_prefixes):
        return False

    body_a = canon_a.split(":", 1)[-1]
    body_b = canon_b.split(":", 1)[-1]
    if len(body_a) < 12 or len(body_b) < 12:
        return body_a == body_b

    toks_a = set(re.findall(r"[a-z0-9_]+", body_a))
    toks_b = set(re.findall(r"[a-z0-9_]+", body_b))
    jaccard = len(toks_a & toks_b) / float(max(len(toks_a | toks_b), 1))
    seq_sim = SequenceMatcher(None, body_a, body_b).ratio()
    return max(jaccard, seq_sim) >= similarity_threshold


def compute_answer_agreement(
    outputs: Sequence[ProposerOutput],
    *,
    query: str = "",
    similarity_threshold: float = 0.78,
) -> AgreementSummary:
    """Cluster non-empty proposer answers and compute consensus metrics.

    When ``query`` contains inline Python assertions or doctests and >= 2 proposers
    return Python functions, upgrades those candidates from syntactic AST keys to
    isolated behavioral equivalence fingerprints so functionally identical
    implementations cluster together while buggy implementations remain divergent.
    """
    canonical_map: dict[str, str] = {}
    valid_outputs: list[ProposerOutput] = []
    code_candidates: dict[str, str] = {}

    for out in outputs:
        canon = extract_canonical_answer(out.answer)
        canonical_map[out.model_id] = canon
        if canon:
            valid_outputs.append(out)
            if canon.startswith(("ast:", "code:")):
                snippet = extract_python_snippet(_THINK_RE.sub("", out.answer).strip())
                if snippet is not None:
                    code_candidates[out.model_id] = snippet

    if query and len(code_candidates) >= 2:
        assertions, probes = _extract_code_probes(query)
        if assertions or probes:
            behavior_keys = _evaluate_code_behavior_keys(code_candidates, assertions, probes)
            if behavior_keys:
                canonical_map.update(behavior_keys)

    if not valid_outputs:
        return AgreementSummary(
            num_valid=0,
            agreement_ratio=0.0,
            is_unanimous=False,
            plurality_count=0,
            plurality_answer="",
            plurality_model_ids=[],
            canonical_answers=canonical_map,
        )

    # Greedy clustering by canonical equivalence.
    clusters: list[list[ProposerOutput]] = []
    cluster_reps: list[str] = []
    for out in valid_outputs:
        canon = canonical_map[out.model_id]
        placed = False
        for idx, rep in enumerate(cluster_reps):
            if answers_equivalent(canon, rep, similarity_threshold=similarity_threshold):
                clusters[idx].append(out)
                placed = True
                break
        if not placed:
            clusters.append([out])
            cluster_reps.append(canon)

    best_cluster = max(clusters, key=len)
    plurality_count = len(best_cluster)
    num_valid = len(valid_outputs)
    ratio = plurality_count / float(num_valid)

    return AgreementSummary(
        num_valid=num_valid,
        agreement_ratio=ratio,
        is_unanimous=(num_valid >= 2 and plurality_count == num_valid),
        plurality_count=plurality_count,
        plurality_answer=best_cluster[0].answer,
        plurality_model_ids=[o.model_id for o in best_cluster],
        canonical_answers=canonical_map,
    )
