"""What the decision loop and typed decisions answer (specs/0055, PY-6),
read strictly from the service's JSON: a field the service always sends is
required, and one it may leave out is ``None`` when it does."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

ACTIONS = ("confirm", "dismiss", "reassign")


@dataclass(frozen=True)
class Decision:
    """A decision model's answer to one case of a task."""

    id: str
    task: str
    time: str
    label: str
    attributes: dict[str, Any] | None
    assignee: str | None
    confidence: float
    threshold: float
    to_person: bool
    """True when the confidence was below the threshold, so the case goes to
    a person with an explanation; False when the answer is advice."""
    model_digest: str
    model_version: int
    runtime_digest: str

    @classmethod
    def from_json(cls, body: dict[str, Any]) -> Decision:
        answer = body["answer"]
        route = body["route"]
        if route not in ("advice", "to_person"):
            raise ValueError(f"the service answered an unknown route {route!r}")
        return cls(
            id=body["id"],
            task=body["task"],
            time=body["time"],
            label=answer["label"],
            attributes=answer.get("attributes"),
            assignee=answer.get("assignee"),
            confidence=body["confidence"],
            threshold=body["threshold"],
            to_person=route == "to_person",
            model_digest=body["model"]["digest"],
            model_version=body["model"]["version"],
            runtime_digest=body["runtime_digest"],
        )


@dataclass(frozen=True)
class Explanation:
    """The local language model's explanation of a decision sent to a
    person: written with its text, or failed with the error."""

    id: str
    written: bool
    text: str | None
    error: str | None

    @classmethod
    def from_json(cls, body: dict[str, Any]) -> Explanation:
        outcome = body["outcome"]
        if outcome == "written":
            return cls(id=body["id"], written=True, text=body["text"], error=None)
        if outcome == "failed":
            return cls(id=body["id"], written=False, text=None, error=body["error"])
        raise ValueError(f"the service answered an unknown outcome {outcome!r}")


@dataclass(frozen=True)
class TypedAnswer:
    """One question's answer: the chosen label of a ``choice``, the level of
    a ``score`` as a number, or for a yes-or-no (``noul``) how true the
    statement is, from 0 to 1."""

    question: str
    type: str
    value: str | float
    confidence: float | None
    probabilities: dict[str, float] | None
    legend: Any
    decision_id: str

    @classmethod
    def from_json(cls, question: str, body: dict[str, Any], decision_id: str) -> TypedAnswer:
        kind = body["type"]
        value_field = {"choice": "choice", "score": "score", "noul": "noul"}.get(kind)
        if value_field is None:
            raise ValueError(f"the service answered an unknown question type {kind!r}")
        return cls(
            question=question,
            type=kind,
            value=body[value_field],
            confidence=body.get("confidence"),
            probabilities=body.get("probabilities"),
            legend=body.get("legend"),
            decision_id=decision_id,
        )


@dataclass(frozen=True)
class TypedDecision:
    """A typed model's answers to the questions of one request."""

    model: str
    answers: dict[str, TypedAnswer]
    state_truncated: bool
    input_tokens: int

    @classmethod
    def from_json(cls, body: dict[str, Any]) -> TypedDecision:
        decisions = body["decisions"]
        return cls(
            model=body["model"],
            answers={
                question: TypedAnswer.from_json(question, answer, decisions[question])
                for question, answer in body["answers"].items()
            },
            state_truncated=body["state_truncated"],
            input_tokens=body["usage"]["input_tokens"],
        )


def action_body(action: str, assignee: str | None, comment: str | None) -> dict[str, Any]:
    """An operator's action, checked before anything is sent (PY-8)."""
    if action not in ACTIONS:
        raise ValueError(f"action must be one of {', '.join(ACTIONS)}, not {action!r}")
    if action == "reassign" and not assignee:
        raise ValueError("reassign needs the assignee who takes the case")
    if action != "reassign" and assignee is not None:
        raise ValueError(f"{action} takes no assignee; only reassign does")
    body: dict[str, Any] = {"action": action}
    if assignee is not None:
        body["assignee"] = assignee
    if comment is not None:
        body["comment"] = comment
    return body


def choice(
    criteria: dict[str, str] | list[str],
    *,
    instructions: str | None = None,
    ordinal: bool | None = None,
) -> dict[str, Any]:
    """A question answered by one of the named options, each with an
    optional description (``{"refund": "Wants money back", ...}``)."""
    question: dict[str, Any] = {"type": "choice", "criteria": criteria}
    if instructions is not None:
        question["instructions"] = instructions
    if ordinal is not None:
        question["ordinal"] = ordinal
    return question


def score(levels: list[str], *, instructions: str | None = None) -> dict[str, Any]:
    """A question answered by a level, lowest first (``["calm", "angry"]``)."""
    question: dict[str, Any] = {"type": "score", "criteria": levels}
    if instructions is not None:
        question["instructions"] = instructions
    return question


def yes_or_no(
    *,
    instructions: str | None = None,
    true: str | None = None,
    false: str | None = None,
) -> dict[str, Any]:
    """A yes-or-no question, answered with how true it is, from 0 to 1;
    ``true`` and ``false`` optionally describe the two ends."""
    if (true is None) != (false is None):
        raise ValueError("describe both answers, true and false, or neither")
    question: dict[str, Any] = {"type": "noul"}
    if instructions is not None:
        question["instructions"] = instructions
    if true is not None:
        question["criteria"] = {"true": true, "false": false}
    return question
