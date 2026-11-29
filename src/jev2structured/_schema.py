"""Translate Jev questions into a JSON-schema structured-output request and back.

Jev answers typed questions (Noul, Choice, Score) about a state. An
OpenAI-compatible endpoint with structured outputs can answer the same
questions if each one becomes a property of a strict JSON schema. Two
answer modes:

``"labels"``: the model picks one value; every rebuilt answer is certain.

========  ==========================================  ==========================
Question  Schema property                             Answer rebuilt as
========  ==========================================  ==========================
Noul      ``boolean``                                 ``noul`` = 1.0 or 0.0
Choice    ``string`` with ``enum`` = the labels       one-hot probabilities
Score     ``string`` with ``enum`` = the level texts  ``score`` = level index
          (``integer`` index when texts collide)
========  ==========================================  ==========================

``"probabilities"``: the model states a probability for every option (one
object per question, keyed ``yes``/``no``, the choice labels, or the score
level numbers ``"0"``, ``"1"``, ...). Distributions are rescaled to sum to 1
when within ``SUM_TOLERANCE`` of it and rejected otherwise. Answers follow the
System One definitions: ``noul`` = p(yes), ``choice`` = the most probable
label, ``score`` = the probability-weighted mean level, ``confidence`` = the
top probability. The numbers are the model's stated beliefs, not calibrated
probabilities from an output distribution.
"""

from __future__ import annotations

import json
import re
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any, Literal

from typesafe_sdk import Choice, Noul, Question, Score, SystemOneResponse

__all__ = ["SUM_TOLERANCE", "AnswerMode", "Plan", "StructuredOutputError", "decode_answers", "plan_request"]

AnswerMode = Literal["labels", "probabilities"]

# A stated distribution may miss 1 by rounding (0.333 x 3); beyond this it is
# a wrong answer, not arithmetic, and is rejected rather than repaired.
SUM_TOLERANCE = 0.02

_NOUL_OPTIONS = ("yes", "no")

# Property that lets the model think before answering, emitted first so it is
# generated first. Not a valid question key after sanitizing (leading "_").
_REASONING_KEY = "_reasoning"

_DEFAULT_SYSTEM_PROMPT = (
    "You are a careful classifier. You are given a state (text or JSON) and a set of "
    "questions about it. Answer every question about the state only, following each "
    "question's instructions and the allowed values. Respond with JSON matching the schema."
)

_PROBABILITIES_SYSTEM_PROMPT = (
    "You are a careful, calibrated classifier. You are given a state (text or JSON) and a set "
    "of questions about it. For every question, consider each option against the state only, "
    "then give every option a probability in [0, 1]; each question's probabilities must sum "
    "to 1. Put probability on other options when the state leaves room for doubt. Respond "
    "with JSON matching the schema."
)


class StructuredOutputError(ValueError):
    """The endpoint returned content that does not answer the questions."""


@dataclass(frozen=True)
class Plan:
    """A compiled request: chat messages, the response format, and the key map."""

    messages: list[dict[str, str]]
    response_format: dict[str, Any]
    # schema property key -> (question name, question)
    keys: dict[str, tuple[str, Noul | Choice | Score]]
    mode: AnswerMode = "labels"


def _text(value: Any) -> str:
    """Render JSON content (instructions, criteria, state) as prompt text."""
    if isinstance(value, str):
        return value
    return json.dumps(value, ensure_ascii=False, indent=2)


def _coerce_question(question: Question) -> Noul | Choice | Score:
    """Accept question objects or the SDK's raw question dictionaries."""
    if isinstance(question, Noul | Choice | Score):
        return question
    match question.get("type"):  # ty: ignore[missing-union-attribute]  # pyright: ignore[reportAttributeAccessIssue]
        case "noul":
            return Noul.model_validate(question)
        case "choice":
            return Choice.model_validate(question)
        case "score":
            return Score.model_validate(question)
        case other:
            raise TypeError(f"jev2structured: unknown question type {other!r}")


def _property_keys(names: list[str]) -> list[str]:
    """Schema-safe, unique property keys for question names (map uses "0:field")."""
    keys: list[str] = []
    seen: set[str] = {_REASONING_KEY}
    for name in names:
        base = re.sub(r"[^A-Za-z0-9_-]", "_", name).lstrip("_") or "q"
        key = base
        n = 2
        while key in seen:
            key = f"{base}_{n}"
            n += 1
        seen.add(key)
        keys.append(key)
    return keys


def _score_labels(question: Score) -> list[str] | None:
    """Level texts usable as an enum, or None when they collide after rendering."""
    labels = [_text(c) for c in question.criteria]
    return labels if len(set(labels)) == len(labels) else None


def _options(question: Noul | Choice | Score) -> list[str]:
    """Keys of a question's probability object in ``"probabilities"`` mode."""
    if isinstance(question, Noul):
        return list(_NOUL_OPTIONS)
    if isinstance(question, Choice):
        return list(question.criteria)
    return [str(i) for i in range(len(question.criteria))]


def _describe(question: Noul | Choice | Score, mode: AnswerMode = "labels") -> str:
    """The question as prose, for both the schema description and the prompt."""
    probabilities = mode == "probabilities"
    parts = [_text(question.instructions) if question.instructions is not None else ""]
    if isinstance(question, Noul):
        parts[0] = parts[0] or "Is this true of the state?"
        yes, no = ("yes", "no") if probabilities else ("true", "false")
        criteria = question.criteria or {}
        if (when_true := criteria.get("true")) is not None:
            parts.append(f"Answer {yes} when: {_text(when_true)}")
        if (when_false := criteria.get("false")) is not None:
            parts.append(f"Answer {no} when: {_text(when_false)}")
        if probabilities:
            parts.append("Give the probability of yes and of no; they must sum to 1.")
        else:
            parts.append("Answer true or false.")
    elif isinstance(question, Choice):
        described = [f"- {label}: {_text(d)}" for label, d in question.criteria.items() if d is not None]
        if described:
            parts.append("Options:\n" + "\n".join(described))
        if probabilities:
            parts.append(
                "Give a probability for every option (" + ", ".join(question.criteria) + "); they must sum to 1."
            )
        else:
            parts.append("Answer with exactly one of: " + ", ".join(question.criteria) + ".")
    else:
        levels = [_text(c) for c in question.criteria]
        parts.append(
            "Rate on this ordered scale, lowest first:\n"
            + "\n".join(f"{i}. {level}" for i, level in enumerate(levels))
        )
        if probabilities:
            parts.append("Give a probability for every level number; they must sum to 1.")
        elif _score_labels(question) is None:
            parts.append("Answer with the level number.")
        else:
            parts.append("Answer with the level text exactly as written.")
    return "\n".join(p for p in parts if p)


def _property_schema(question: Noul | Choice | Score, mode: AnswerMode) -> dict[str, Any]:
    description = _describe(question, mode)
    if mode == "probabilities":
        options = _options(question)
        return {
            "type": "object",
            "description": description,
            "properties": {option: {"type": "number"} for option in options},
            "required": options,
            "additionalProperties": False,
        }
    if isinstance(question, Noul):
        return {"type": "boolean", "description": description}
    if isinstance(question, Choice):
        return {"type": "string", "enum": list(question.criteria), "description": description}
    labels = _score_labels(question)
    if labels is None:
        return {"type": "integer", "enum": list(range(len(question.criteria))), "description": description}
    return {"type": "string", "enum": labels, "description": description}


def plan_request(
    state: Any,
    questions: Mapping[str, Question],
    *,
    reasoning: bool = False,
    system_prompt: str | None = None,
    mode: AnswerMode = "labels",
) -> Plan:
    """Compile a System One request into chat messages and a strict JSON schema."""
    if mode not in ("labels", "probabilities"):
        raise ValueError(f"jev2structured: answers must be 'labels' or 'probabilities', got {mode!r}")
    if not questions:
        raise ValueError("jev2structured: questions must be nonempty")
    names = list(questions)
    compiled = [_coerce_question(questions[name]) for name in names]
    keys = _property_keys(names)

    properties: dict[str, Any] = {}
    if reasoning:
        properties[_REASONING_KEY] = {
            "type": "string",
            "description": "Brief reasoning about the state before answering the questions.",
        }
    for key, question in zip(keys, compiled, strict=True):
        properties[key] = _property_schema(question, mode)

    schema = {
        "type": "object",
        "properties": properties,
        "required": list(properties),
        "additionalProperties": False,
    }
    listing = "\n\n".join(
        f"[{key}]\n{_describe(question, mode)}" for key, question in zip(keys, compiled, strict=True)
    )
    user = f"State:\n{_text(state)}\n\nQuestions (answer each under its key):\n\n{listing}"
    return Plan(
        messages=[
            {
                "role": "system",
                "content": system_prompt
                or (_PROBABILITIES_SYSTEM_PROMPT if mode == "probabilities" else _DEFAULT_SYSTEM_PROMPT),
            },
            {"role": "user", "content": user},
        ],
        response_format={
            "type": "json_schema",
            "json_schema": {"name": "answers", "strict": True, "schema": schema},
        },
        keys={key: (name, q) for key, name, q in zip(keys, names, compiled, strict=True)},
        mode=mode,
    )


def _noul_answer(key: str, value: Any) -> dict[str, Any]:
    if not isinstance(value, bool):
        raise StructuredOutputError(f"answer {key!r}: expected a boolean, got {value!r}")
    return {"type": "noul", "noul": 1.0 if value else 0.0}


def _choice_answer(key: str, question: Choice, value: Any) -> dict[str, Any]:
    if not isinstance(value, str) or value not in question.criteria:
        raise StructuredOutputError(
            f"answer {key!r}: expected one of {list(question.criteria)}, got {value!r}"
        )
    return {
        "type": "choice",
        "choice": value,
        "confidence": 1.0,
        "probabilities": {label: 1.0 if label == value else 0.0 for label in question.criteria},
    }


def _score_answer(key: str, question: Score, value: Any) -> dict[str, Any]:
    labels = _score_labels(question)
    if labels is None:
        valid = isinstance(value, int) and not isinstance(value, bool) and 0 <= value < len(question.criteria)
        index = value if valid else -1
    else:
        index = labels.index(value) if isinstance(value, str) and value in labels else -1
    if index < 0:
        expected = labels if labels is not None else f"an integer in [0, {len(question.criteria) - 1}]"
        raise StructuredOutputError(f"answer {key!r}: expected {expected}, got {value!r}")
    return {
        "type": "score",
        "score": float(index),
        "confidence": 1.0,
        "legend": dict(enumerate(question.criteria)),
        "probabilities": {i: 1.0 if i == index else 0.0 for i in range(len(question.criteria))},
    }


def _distribution(key: str, options: list[str], value: Any) -> list[float]:
    """Validate a stated distribution over ``options``; rescale rounding, reject the rest."""
    if not isinstance(value, dict) or set(value) != set(options):
        raise StructuredOutputError(f"answer {key!r}: expected probabilities for {options}, got {value!r}")
    probs: list[float] = []
    for option in options:
        p = value[option]
        if isinstance(p, bool) or not isinstance(p, int | float) or not 0.0 <= p <= 1.0:
            raise StructuredOutputError(f"answer {key!r}: probability of {option!r} must be in [0, 1], got {p!r}")
        probs.append(float(p))
    total = sum(probs)
    if abs(total - 1.0) > SUM_TOLERANCE:
        raise StructuredOutputError(f"answer {key!r}: probabilities sum to {total:g}, not 1")
    return [p / total for p in probs]


def _probability_answer(key: str, question: Noul | Choice | Score, value: Any) -> dict[str, Any]:
    probs = _distribution(key, _options(question), value)
    if isinstance(question, Noul):
        return {"type": "noul", "noul": probs[0]}
    top = max(range(len(probs)), key=probs.__getitem__)  # first maximum wins ties
    if isinstance(question, Choice):
        labels = list(question.criteria)
        return {
            "type": "choice",
            "choice": labels[top],
            "confidence": probs[top],
            "probabilities": dict(zip(labels, probs, strict=True)),
        }
    return {
        "type": "score",
        "score": sum(i * p for i, p in enumerate(probs)),
        "confidence": probs[top],
        "legend": dict(enumerate(question.criteria)),
        "probabilities": dict(enumerate(probs)),
    }


def decode_answers(
    plan: Plan,
    content: str | None,
    *,
    model: str,
    input_tokens: int | None,
    output_tokens: int | None,
) -> SystemOneResponse:
    """Validate the endpoint's JSON and rebuild it as a ``SystemOneResponse``."""
    if not content:
        raise StructuredOutputError("the endpoint returned no content (refusal or empty message)")
    try:
        decoded = json.loads(content)
    except json.JSONDecodeError as exc:
        raise StructuredOutputError(f"the endpoint returned invalid JSON: {exc}") from exc
    if not isinstance(decoded, dict):
        raise StructuredOutputError(f"expected a JSON object, got {type(decoded).__name__}")

    answers: dict[str, dict[str, Any]] = {}
    for key, (name, question) in plan.keys.items():
        if key not in decoded:
            raise StructuredOutputError(f"answer {key!r} is missing")
        value = decoded[key]
        if plan.mode == "probabilities":
            answers[name] = _probability_answer(key, question, value)
        elif isinstance(question, Noul):
            answers[name] = _noul_answer(key, value)
        elif isinstance(question, Choice):
            answers[name] = _choice_answer(key, question, value)
        else:
            answers[name] = _score_answer(key, question, value)

    return SystemOneResponse.model_validate(
        {
            "model": model,
            "usage": {"input_tokens": input_tokens, "output_tokens": output_tokens},
            "answers": answers,
        }
    )
