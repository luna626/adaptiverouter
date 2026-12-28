"""Prompt builders for layer-1 screening, intermediate self/cross-assessment, and final aggregation."""

from __future__ import annotations

from collections.abc import Sequence

from adaptiverouter.types import LLMMessage, ProposerOutput


def build_layer1_messages(
    query: str,
    *,
    enable_self_assessment: bool = True,
) -> list[LLMMessage]:
    """Build layer-1 proposer messages (Appendix A, Figure 6)."""
    if not enable_self_assessment:
        return [
            LLMMessage(
                role="system",
                content=(
                    "You are participating in a multi-agent reasoning task. "
                    "Provide a clear, accurate, and concise final answer."
                ),
            ),
            LLMMessage(role="user", content=f"User query:\n{query}"),
        ]

    system_prompt = (
        "You are participating in a multi-agent reasoning task.\n"
        "1. Give a concise, accurate answer (brief final answer or clean code only).\n"
        "2. Rate your answer's correctness in [0.0, 0.95] (<=0.60 if uncertain; >=0.90 only if verified).\n"
        'Return ONLY valid JSON (escape backslashes): {"answer": "<answer>", "self_score": <float>}'
    )
    return [
        LLMMessage(role="system", content=system_prompt),
        LLMMessage(role="user", content=f"User query:\n{query}"),
    ]


def build_intermediate_messages(
    query: str,
    prior_outputs: Sequence[ProposerOutput],
    *,
    enable_self_assessment: bool = True,
    enable_cross_assessment: bool = False,
) -> list[LLMMessage]:
    """Build intermediate layer (l >= 2) proposer messages (Appendix A, Figure 7).

    Cross-assessment instructions are included only for designated cross-judge(s)
    so other proposers do not spend completion tokens generating unused peer scores.
    """
    answer_lines = [
        f"ANSWER_{idx}: {out.answer}" for idx, out in enumerate(prior_outputs)
    ]
    answer_block = "\n".join(answer_lines)

    if not enable_self_assessment and not enable_cross_assessment:
        system_prompt = (
            "You are participating in a multi-agent reasoning task. "
            "Review the candidate answers from the previous round, correct any errors, "
            "and produce an improved, accurate answer to the user's query."
        )
        user_prompt = (
            f"User query:\n{query}\n\n"
            f"Here are several answers from other LLMs:\n{answer_block}"
        )
        return [
            LLMMessage(role="system", content=system_prompt),
            LLMMessage(role="user", content=user_prompt),
        ]

    objectives = [
        "1. Review prior answers and give a concise, improved answer."
    ]
    schema_parts = ['"answer": "<answer>"']
    step_num = 2
    if enable_self_assessment:
        objectives.append(
            f"{step_num}. Rate your answer's correctness in [0.0, 0.95] (<=0.60 if uncertain; >=0.90 only if verified)."
        )
        schema_parts.append('"self_score": <float>')
        step_num += 1
    if enable_cross_assessment:
        objectives.append(
            f"{step_num}. Score each ANSWER_i in [0, 1] (0 = wrong, 1 = perfect)."
        )
        schema_parts.append('"peer_scores": [<float>, ...]')

    system_prompt = (
        "You are participating in a multi-agent reasoning task.\n"
        + "\n".join(objectives)
        + "\nReturn ONLY valid JSON (escape backslashes): {"
        + ", ".join(schema_parts)
        + "}"
    )
    user_prompt = (
        f"User query:\n{query}\n\n"
        f"Here are several answers from other LLMs:\n{answer_block}"
    )
    return [
        LLMMessage(role="system", content=system_prompt),
        LLMMessage(role="user", content=user_prompt),
    ]


def build_aggregator_messages(
    query: str,
    prior_outputs: Sequence[ProposerOutput],
) -> list[LLMMessage]:
    """Build final aggregation layer messages (Appendix A, Figure 8)."""
    responses_block = "\n".join(
        f"{idx + 1}. {out.answer}" for idx, out in enumerate(prior_outputs)
    )
    system_prompt = (
        "You have been provided with a set of responses from various models to the user's query. "
        "Your task is to synthesize these responses into a single, high-quality answer. "
        "Critically evaluate the information given, correct any mistakes, and produce a coherent, "
        "accurate, well-structured response."
    )
    user_prompt = (
        f"User query:\n{query}\n\n"
        f"Responses from models:\n{responses_block}"
    )
    return [
        LLMMessage(role="system", content=system_prompt),
        LLMMessage(role="user", content=user_prompt),
    ]


def build_sparse_judge_messages(
    query: str,
    prior_outputs: Sequence[ProposerOutput],
    *,
    keep_k: int,
) -> list[LLMMessage]:
    """Build external judge prompt for the Sparse MoA baseline."""
    answer_block = "\n".join(
        f"ANSWER_{idx}: {out.answer}" for idx, out in enumerate(prior_outputs)
    )
    system_prompt = (
        "You are an impartial judge evaluating candidate answers to a user query. "
        f"Score each ANSWER_i in [0, 1] and select the top {keep_k} indices. "
        'Return ONLY a valid JSON object: {"scores": [<float>, ...], "selected_indices": [<int>, ...]}.'
    )
    user_prompt = (
        f"User query:\n{query}\n\n"
        f"Here are several answers from other LLMs:\n{answer_block}"
    )
    return [
        LLMMessage(role="system", content=system_prompt),
        LLMMessage(role="user", content=user_prompt),
    ]
