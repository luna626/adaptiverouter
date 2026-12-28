"""Resilient JSON and score parser for structured proposer and judge outputs."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class ParsedAssessment:
    answer: str
    self_score: float | None
    peer_scores: list[float]
    parse_fallback: bool = False


_THINK_TAG_RE = re.compile(r"<think>.*?</think>", flags=re.S | re.I)
_FENCE_RE = re.compile(r"```(?:json)?\s*(\{.*?\})\s*```", flags=re.S | re.I)
# Repair invalid JSON backslash escapes commonly produced by LaTeX (\frac, \cdot, \psi, \boxed).
# Only double-escapes backslashes not already starting a valid JSON escape token.
_INVALID_JSON_ESCAPE_RE = re.compile(r'\\(?!["\\/bfnrtu])')
# Restore LaTeX commands accidentally turned into ASCII control chars (\b, \f, \r, \t) by json.loads.
_LATEX_CTRL_RE = re.compile(
    r"\x08(?=[a-zA-Z])|\x0c(?=[a-zA-Z])|\x0d(?=ight|ho)|\x09(?=ext|imes|heta|frac)"
)
_CTRL_TO_LATEX = {"\x08": r"\b", "\x0c": r"\f", "\x0d": r"\r", "\x09": r"\t"}


def _restore_latex_escapes(text: str) -> str:
    return _LATEX_CTRL_RE.sub(lambda m: _CTRL_TO_LATEX[m.group(0)], text)


def _strip_thinking_and_fences(raw: str) -> str:
    cleaned = _THINK_TAG_RE.sub("", raw).strip()
    fence_match = _FENCE_RE.search(cleaned)
    if fence_match:
        return fence_match.group(1).strip()
    return cleaned


def _clamp_score(val: Any) -> float | None:
    try:
        num = float(val)
    except (TypeError, ValueError):
        return None
    if num != num:  # NaN guard
        return None
    # Handle models that mistakenly score out of 10 or 100.
    if 1.0 < num <= 10.0:
        num /= 10.0
    elif 10.0 < num <= 100.0:
        num /= 100.0
    return max(0.0, min(1.0, num))


def _loads_relaxed(snippet: str) -> dict[str, Any] | None:
    """Parse a JSON object, tolerating literal newlines and unescaped LaTeX backslashes."""
    for candidate, strict in (
        (snippet, True),
        (snippet, False),
        (_INVALID_JSON_ESCAPE_RE.sub(r"\\\\", snippet), False),
    ):
        try:
            parsed = json.loads(candidate, strict=strict)
            if isinstance(parsed, dict):
                return parsed
        except json.JSONDecodeError:
            continue
    return None


def _try_extract_json_obj(text: str) -> dict[str, Any] | None:
    direct = _loads_relaxed(text)
    if direct is not None:
        return direct

    start = text.find("{")
    end = text.rfind("}")
    if start != -1 and end != -1 and end > start:
        sliced = _loads_relaxed(text[start : end + 1])
        if sliced is not None:
            return sliced

    # Scan individual '{' positions (handles preamble braces like "$A = \{1, 2\}$" before the JSON).
    decoder = json.JSONDecoder(strict=False)
    repaired = _INVALID_JSON_ESCAPE_RE.sub(r"\\\\", text)
    best: dict[str, Any] | None = None
    for src in (text, repaired):
        pos = 0
        while True:
            idx = src.find("{", pos)
            if idx == -1:
                break
            try:
                obj, end_idx = decoder.raw_decode(src, idx)
                if isinstance(obj, dict):
                    best = obj
                    if "answer" in obj or "self_score" in obj or "peer_scores" in obj:
                        return obj
                pos = max(idx + 1, end_idx)
            except json.JSONDecodeError:
                pos = idx + 1
        if best is not None:
            return best
    return None


def parse_proposer_response(
    raw_text: str,
    *,
    expect_json: bool = True,
    expect_self_score: bool = True,
    expected_peer_count: int = 0,
    default_self_score: float = 0.5,
) -> ParsedAssessment:
    """Parse answer, self_score, and peer_scores cleanly with safe fallbacks."""
    cleaned = _strip_thinking_and_fences(raw_text)
    if not expect_json:
        return ParsedAssessment(
            answer=cleaned,
            self_score=None,
            peer_scores=[],
            parse_fallback=False,
        )

    obj = _try_extract_json_obj(cleaned)
    if obj is None:
        # Regex fallback if model returned prose with inline score.
        score_match = re.search(r'"?self_score"?\s*[:=]\s*([0-9]*\.?[0-9]+)', cleaned)
        score = (
            (_clamp_score(score_match.group(1)) if score_match else default_self_score)
            if expect_self_score
            else None
        )
        return ParsedAssessment(
            answer=cleaned,
            self_score=score,
            peer_scores=[],
            parse_fallback=True,
        )

    answer = _restore_latex_escapes(str(obj.get("answer", "")).strip())
    fallback = False
    if not answer:
        answer = cleaned
        fallback = True

    self_score: float | None = None
    if expect_self_score:
        self_score = _clamp_score(obj.get("self_score"))
        if self_score is None:
            self_score = default_self_score
            fallback = True

    peer_scores: list[float] = []
    raw_peers = obj.get("peer_scores")
    if isinstance(raw_peers, list):
        for item in raw_peers:
            c = _clamp_score(item)
            if c is not None:
                peer_scores.append(c)
    if expected_peer_count > 0:
        if len(peer_scores) < expected_peer_count:
            fallback = True
        elif len(peer_scores) > expected_peer_count:
            peer_scores = peer_scores[:expected_peer_count]

    return ParsedAssessment(
        answer=answer,
        self_score=self_score,
        peer_scores=peer_scores,
        parse_fallback=fallback,
    )
