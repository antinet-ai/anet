"""Typed decisions through the SDK (specs/0055, PY-5, PY-6, PY-8)."""

import pytest
from conftest import setting

import antinet

STATE = "Third time this year you've double-charged me. I want my money back today."


def test_three_questions_are_answered_and_one_answer_is_acted_on():
    model = setting("ANET_TEST_TYPED_MODEL_NAME")
    with antinet.connect() as program:
        assert model in [listed["name"] for listed in program.typed_models()]
        program.load_typed(model)
        decided = program.decide_typed(
            model,
            STATE,
            {
                "intent": antinet.choice(
                    {"refund": "Wants money back", "invoice": "Needs an invoice", "other": "Anything else"},
                    instructions="What does the customer want?",
                ),
                "urgent": antinet.yes_or_no(instructions="Is this urgent?"),
                "frustration": antinet.score(
                    ["calm", "annoyed", "angry"], instructions="How frustrated is the customer?"
                ),
            },
        )
        assert isinstance(decided, antinet.TypedDecision)
        assert decided.model == model and decided.state_truncated is False
        assert decided.input_tokens > 0
        intent = decided.answers["intent"]
        assert intent.type == "choice" and intent.value in ("refund", "invoice", "other")
        assert 0.0 <= intent.confidence <= 1.0
        assert set(intent.probabilities) == {"refund", "invoice", "other"}
        urgent = decided.answers["urgent"]
        assert urgent.type == "noul" and 0.0 <= urgent.value <= 1.0
        assert urgent.confidence is None
        frustration = decided.answers["frustration"]
        assert frustration.type == "score" and isinstance(frustration.value, float)
        # A score's probabilities are keyed by level, lowest first; its legend
        # names the levels.
        assert set(frustration.probabilities) == {"0", "1", "2"}
        assert len(frustration.legend) == 3
        assert len({answer.decision_id for answer in decided.answers.values()}) == 3

        with pytest.raises(antinet.AntinetError) as refused:
            program.act_typed(model, intent.decision_id, "confirm")
        assert refused.value.status == 403

        with antinet.connect() as operator:
            operator.login(setting("ANET_TEST_OPERATOR"), setting("ANET_TEST_PASSWORD"))
            operator.act_typed(model, intent.decision_id, "confirm")

        assert program.unload_typed(model)
