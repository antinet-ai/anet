"""The decision loop through the SDK (specs/0055, PY-2, PY-4, PY-6, PY-8):
the program decides, a person acts, an observer reads the records."""

import json

import pytest
from conftest import setting

import antinet


def person(name_setting: str) -> antinet.Client:
    client = antinet.connect()
    client.login(setting(name_setting), setting("ANET_TEST_PASSWORD"))
    return client


def test_a_case_goes_to_a_person_who_acts_and_the_records_hold_it():
    task = setting("ANET_TEST_TASK")
    calm_case = json.loads(setting("ANET_TEST_CALM_CASE"))
    with antinet.connect() as program:
        assert task in [listed["name"] for listed in program.tasks()]
        loaded = program.load_task(task)
        assert loaded["loaded"] is True

        decision = program.decide(task, calm_case)
        assert isinstance(decision, antinet.Decision)
        assert decision.task == task
        assert decision.to_person is True
        assert decision.confidence < decision.threshold
        assert decision.label == "not-real"
        assert len(decision.id) == 64 and len(decision.model_digest) == 64
        assert decision.model_version == 1

        explanation = program.explanation(task, decision.id)
        assert explanation.written, explanation.error
        assert explanation.id == decision.id and explanation.text.strip()

        with pytest.raises(antinet.AntinetError) as refused:
            program.act(task, decision.id, "confirm")
        assert refused.value.status == 403

    with person("ANET_TEST_OPERATOR") as operator:
        operator.act(task, decision.id, "reassign", assignee="night shift", comment="check the seal")

    with person("ANET_TEST_OBSERVER") as observer:
        records = observer.records()["records"]
    decided = [record for record in records if record.get("id") == decision.id]
    acted = [record for record in records if record.get("decision") == decision.id and "action" in record]
    assert decided and decided[0]["sent_to_person"] is True
    assert acted and acted[0]["action"] == "reassign" and acted[0]["assignee"] == "night shift"
