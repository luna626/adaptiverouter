"""Lightweight loader converting verifiable benchmark slices into JSONL.

Supported public benchmarks (no gated auth required):
- ``gsm8k`` (grade-school math)
- ``math500`` / ``math500_hard`` (HuggingFaceH4/MATH-500, Level 4-5 competition math)
- ``arc_challenge`` / ``arc_easy`` (AI2 ARC science MCQ)
- ``mmlu_pro`` (TIGER-Lab/MMLU-Pro, 10-option hard STEM/reasoning MCQ)
- ``mbpp`` (Google sanitized Python programming)
- ``humaneval`` (OpenAI HumanEval algorithmic Python)

Uses the public HuggingFace Datasets Server HTTP API via ``httpx`` (already a core
dependency) so users do not need to install the heavy ``datasets`` package, and also
supports offline conversion from local raw JSON/JSONL files.
"""

from __future__ import annotations

import json
import re
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import httpx

HF_ROWS_ENDPOINT = "https://datasets-server.huggingface.co/rows"

BENCHMARK_SPECS: dict[str, dict[str, str]] = {
    "gsm8k": {
        "dataset": "openai/gsm8k",
        "config": "main",
        "split": "test",
    },
    "math500": {
        "dataset": "HuggingFaceH4/MATH-500",
        "config": "default",
        "split": "test",
    },
    "math500_hard": {
        "dataset": "HuggingFaceH4/MATH-500",
        "config": "default",
        "split": "test",
    },
    "arc_challenge": {
        "dataset": "allenai/ai2_arc",
        "config": "ARC-Challenge",
        "split": "test",
    },
    "arc_easy": {
        "dataset": "allenai/ai2_arc",
        "config": "ARC-Easy",
        "split": "test",
    },
    "mmlu_pro": {
        "dataset": "TIGER-Lab/MMLU-Pro",
        "config": "default",
        "split": "test",
    },
    "mbpp": {
        "dataset": "google-research-datasets/mbpp",
        "config": "sanitized",
        "split": "test",
    },
    "humaneval": {
        "dataset": "openai/openai_humaneval",
        "config": "openai_humaneval",
        "split": "test",
    },
}

_MMLU_PRO_DOMAIN_MAP: dict[str, str] = {
    "math": "math",
    "computer science": "coding",
    "biology": "science_bio",
    "chemistry": "science_bio",
    "physics": "science_bio",
    "health": "science_bio",
    "engineering": "science_bio",
    "philosophy": "logic",
    "law": "logic",
    "psychology": "logic",
    "economics": "logic",
    "business": "logic",
    "history": "reading_qa",
}


def normalize_gsm8k_row(row: dict[str, Any], index: int) -> dict[str, Any]:
    """Convert a raw GSM8K row into the adaptiverouter JSONL schema."""
    question = str(row["question"]).strip()
    raw_answer = str(row["answer"]).strip()
    final_ans = raw_answer.split("####")[-1].strip() if "####" in raw_answer else raw_answer
    clean_num = final_ans.replace(",", "").strip()
    aliases = [clean_num] if clean_num != final_ans else []
    return {
        "id": f"gsm8k-{index:04d}",
        "source": "gsm8k",
        "domain": "math",
        "difficulty": 0.45,
        "query": f"{question}\nProvide the final numeric answer as 'Final Answer: <number>'.",
        "answer": final_ans,
        "aliases": aliases,
        "distractors": [],
        "test_cases": [],
    }


def _is_clean_verifiable_math_answer(answer: str) -> bool:
    """Filter MATH-500 answers to unambiguous scalar/fraction/short symbolic answers."""
    ans = answer.strip()
    if not ans or len(ans) > 20:
        return False
    if any(tok in ans for tok in (r"\begin", r"\text", ",", "(", "[", ":")):
        return False
    # Accept integers, decimals, and simple fractions like \frac{3}{4} or -5/7.
    if re.fullmatch(r"[+-]?\d+(?:\.\d+)?(?:/\d+)?", ans):
        return True
    return bool(re.fullmatch(r"-?\\(?:d|t)?frac\{[+-]?\d+\}\{[+-]?\d+\}", ans))


def normalize_math500_row(
    row: dict[str, Any],
    index: int,
    *,
    source_name: str = "math500",
) -> dict[str, Any]:
    """Convert a raw HuggingFaceH4/MATH-500 row into the adaptiverouter JSONL schema."""
    problem = str(row["problem"]).strip()
    answer = str(row["answer"]).strip()
    level = int(row.get("level", 4))
    uid = str(row.get("unique_id", f"{index:04d}")).replace("/", "-").replace(".json", "")

    aliases: list[str] = []
    frac = re.fullmatch(r"(-?)\\(?:d|t)?frac\{([+-]?\d+)\}\{([+-]?\d+)\}", answer)
    if frac:
        aliases.append(f"{frac.group(1)}{frac.group(2)}/{frac.group(3)}")

    return {
        "id": f"{source_name}-{uid}",
        "source": source_name,
        "domain": "math",
        "difficulty": round(min(0.95, 0.25 + 0.14 * level), 2),
        "query": (
            f"{problem}\n\n"
            "Solve carefully and provide ONLY the exact simplified value on the last line as "
            "'Final Answer: <value>'."
        ),
        "answer": answer,
        "aliases": aliases,
        "distractors": [],
        "test_cases": [],
    }


def normalize_arc_row(
    row: dict[str, Any],
    index: int,
    *,
    source_name: str = "arc_challenge",
) -> dict[str, Any]:
    """Convert a raw AI2 ARC row into the adaptiverouter JSONL schema."""
    question = str(row["question"]).strip()
    choices = row["choices"]
    labels: list[str] = [str(lbl) for lbl in choices["label"]]
    texts: list[str] = [str(txt) for txt in choices["text"]]
    answer_key = str(row["answerKey"]).strip()

    formatted_choices = "\n".join(f"{lbl}. {txt}" for lbl, txt in zip(labels, texts, strict=True))
    answer_text = ""
    distractors: list[str] = []
    for lbl, txt in zip(labels, texts, strict=True):
        if lbl == answer_key:
            answer_text = txt
        else:
            distractors.append(lbl)

    aliases = [f"{answer_key}. {answer_text}", answer_text] if answer_text else []
    return {
        "id": f"{source_name}-{row.get('id', index)}",
        "source": source_name,
        "domain": "science_bio",
        "difficulty": 0.45 if source_name == "arc_challenge" else 0.30,
        "query": (
            f"{question}\n\nChoices:\n{formatted_choices}\n\n"
            "Select the correct option label and respond with 'Final Answer: <label>'."
        ),
        "answer": answer_key,
        "aliases": aliases,
        "distractors": distractors,
        "test_cases": [],
    }


def normalize_mmlu_pro_row(row: dict[str, Any], index: int) -> dict[str, Any]:
    """Convert a raw TIGER-Lab/MMLU-Pro 10-option row into the adaptiverouter JSONL schema."""
    question = str(row["question"]).strip()
    options: list[str] = [str(opt).strip() for opt in row["options"]]
    answer_key = str(row["answer"]).strip().upper()
    category = str(row.get("category", "other")).strip().lower()
    domain = _MMLU_PRO_DOMAIN_MAP.get(category, "logic")

    labels = [chr(ord("A") + i) for i in range(len(options))]
    formatted_choices = "\n".join(
        f"{lbl}. {txt}" for lbl, txt in zip(labels, options, strict=True)
    )
    answer_text = ""
    distractors: list[str] = []
    for lbl, txt in zip(labels, options, strict=True):
        if lbl == answer_key:
            answer_text = txt
        else:
            distractors.append(lbl)

    last_lbl = labels[-1] if labels else "J"
    aliases = [f"{answer_key}. {answer_text}"] if answer_text else []
    return {
        "id": f"mmlu_pro-{row.get('question_id', index)}",
        "source": "mmlu_pro",
        "domain": domain,
        "difficulty": 0.78,
        "query": (
            f"{question}\n\nChoices:\n{formatted_choices}\n\n"
            f"Select the single best option letter (A-{last_lbl}) and end with "
            "'Final Answer: <letter>'."
        ),
        "answer": answer_key,
        "aliases": aliases,
        "distractors": distractors,
        "test_cases": [],
    }


def normalize_mbpp_row(row: dict[str, Any], index: int) -> dict[str, Any]:
    """Convert a raw MBPP sanitized row into the adaptiverouter JSONL schema."""
    prompt = str(row.get("prompt") or row.get("text", "")).strip()
    code = str(row.get("code", "")).strip()
    test_imports = [str(imp) for imp in row.get("test_imports", []) if str(imp).strip()]
    test_list = [str(t) for t in row.get("test_list", []) if str(t).strip()]

    fn_match = re.search(r"def\s+([a-zA-Z_][a-zA-Z0-9_]*)\s*\(([^)]*)\)", code)
    fn_sig = f"def {fn_match.group(1)}({fn_match.group(2)})" if fn_match else ""
    first_test = test_list[0] if test_list else ""

    query_parts = [prompt]
    if fn_sig:
        query_parts.append(f"Use the function signature `{fn_sig}`.")
    if first_test:
        query_parts.append(f"Example assertion: `{first_test}`.")
    query_parts.append("Return valid Python code implementing the function.")

    all_tests = [*test_imports, *test_list]
    return {
        "id": f"mbpp-{row.get('task_id', index)}",
        "source": "mbpp",
        "domain": "coding",
        "difficulty": 0.50,
        "query": "\n".join(query_parts),
        "answer": code,
        "aliases": [fn_match.group(1)] if fn_match else [],
        "distractors": ["def placeholder(): return None"],
        "test_cases": all_tests,
    }


def normalize_humaneval_row(row: dict[str, Any], index: int) -> dict[str, Any]:
    """Convert a raw OpenAI HumanEval row into the adaptiverouter JSONL schema."""
    prompt = str(row["prompt"]).rstrip()
    canonical = str(row.get("canonical_solution", ""))
    test_code = str(row["test"]).strip()
    entry_point = str(row["entry_point"]).strip()
    task_id = str(row.get("task_id", f"HumanEval/{index}")).replace("/", "-").lower()

    query = (
        "Complete the following Python function. Return valid, self-contained Python code "
        "including any necessary imports and the full function definition:\n\n"
        f"```python\n{prompt}\n```"
    )
    return {
        "id": task_id,
        "source": "humaneval",
        "domain": "coding",
        "difficulty": 0.72,
        "query": query,
        "answer": prompt + "\n" + canonical,
        "aliases": [entry_point],
        "distractors": [f"def {entry_point}(*args, **kwargs): return None"],
        "test_cases": [test_code, f"check({entry_point})"],
    }


def normalize_benchmark_rows(
    benchmark_name: str,
    rows: Sequence[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Normalize raw rows for a supported benchmark name."""
    name = benchmark_name.strip().lower()
    if name == "gsm8k":
        return [normalize_gsm8k_row(r, i) for i, r in enumerate(rows)]
    if name == "math500":
        return [normalize_math500_row(r, i, source_name="math500") for i, r in enumerate(rows)]
    if name == "math500_hard":
        filtered = [
            r
            for r in rows
            if int(r.get("level", 0)) >= 4
            and _is_clean_verifiable_math_answer(str(r.get("answer", "")))
        ]
        return [
            normalize_math500_row(r, i, source_name="math500_hard")
            for i, r in enumerate(filtered)
        ]
    if name in {"arc_challenge", "arc_easy", "arc"}:
        src = "arc_challenge" if name == "arc" else name
        return [normalize_arc_row(r, i, source_name=src) for i, r in enumerate(rows)]
    if name == "mmlu_pro":
        return [normalize_mmlu_pro_row(r, i) for i, r in enumerate(rows)]
    if name == "mbpp":
        return [normalize_mbpp_row(r, i) for i, r in enumerate(rows)]
    if name == "humaneval":
        return [normalize_humaneval_row(r, i) for i, r in enumerate(rows)]
    raise ValueError(
        f"Unsupported benchmark '{benchmark_name}'. "
        f"Supported: {', '.join(sorted(BENCHMARK_SPECS.keys()))}"
    )


def fetch_hf_rows(
    benchmark_name: str,
    *,
    limit: int = 10,
    offset: int = 0,
    timeout_s: float = 20.0,
) -> list[dict[str, Any]]:
    """Fetch a lightweight slice from HuggingFace Datasets Server using httpx."""
    key = benchmark_name.strip().lower()
    if key == "arc":
        key = "arc_challenge"
    if key not in BENCHMARK_SPECS:
        raise ValueError(
            f"Unsupported benchmark '{benchmark_name}'. "
            f"Supported: {', '.join(sorted(BENCHMARK_SPECS.keys()))}"
        )
    spec = BENCHMARK_SPECS[key]
    normalized: list[dict[str, Any]] = []
    target = max(1, limit)
    cursor = max(0, offset)
    max_scan = max(target * 6, 120) if key == "math500_hard" else target

    with httpx.Client(timeout=timeout_s) as client:
        scanned = 0
        while len(normalized) < target and scanned < max_scan:
            needed = target - len(normalized)
            batch_len = min(100, max(needed * 3, 25) if key == "math500_hard" else needed)
            resp = client.get(
                HF_ROWS_ENDPOINT,
                params={
                    "dataset": spec["dataset"],
                    "config": spec["config"],
                    "split": spec["split"],
                    "offset": cursor,
                    "length": batch_len,
                },
            )
            resp.raise_for_status()
            payload = resp.json()
            batch_rows = [entry["row"] for entry in payload.get("rows", [])]
            if not batch_rows:
                break
            cursor += len(batch_rows)
            scanned += len(batch_rows)
            normalized.extend(normalize_benchmark_rows(key, batch_rows))

    return normalized[:target]


def load_local_raw_rows(path: str | Path, benchmark_name: str, limit: int | None = None) -> list[dict[str, Any]]:
    """Convert a local raw JSON or JSONL dump of a supported benchmark offline."""
    text = Path(path).read_text(encoding="utf-8").strip()
    if not text:
        return []
    if text.startswith("["):
        raw = json.loads(text)
    else:
        raw = [json.loads(line) for line in text.splitlines() if line.strip()]
    recs = normalize_benchmark_rows(benchmark_name, raw)
    return recs[:limit] if limit is not None else recs


def write_benchmark_jsonl(records: Sequence[dict[str, Any]], output_path: str | Path) -> Path:
    """Write normalized benchmark records into the standard JSONL schema."""
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as f:
        for rec in records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    return out


def prepare_benchmark_slice(
    benchmarks: Sequence[str],
    *,
    per_benchmark: int = 10,
    offset: int = 0,
    output_path: str | Path = "data/real_benchmark_slice.jsonl",
) -> tuple[Path, list[dict[str, Any]]]:
    """Fetch and merge verifiable slices from supported benchmarks into one JSONL file."""
    all_records: list[dict[str, Any]] = []
    for name in benchmarks:
        all_records.extend(fetch_hf_rows(name, limit=per_benchmark, offset=offset))
    saved = write_benchmark_jsonl(all_records, output_path)
    return saved, all_records
