"""Setting a company site up through the SDK (specs/0179, SDR-1 to SDR-9):
a folder and a program are connected, a model gets limits of its own, and
people and programs are added and removed. Each test leaves the site as it
found it, since the other SDKs' suites run on the same one."""

import json
import os

import pytest
from conftest import setting

import antinet

WEAK_PASSWORD = "pw-7391"
PASSWORD = "nine quiet lanterns at dusk"


def person(name_setting: str, password_setting: str = "ANET_TEST_PASSWORD") -> antinet.Client:
    client = antinet.connect()
    client.login(setting(name_setting), setting(password_setting))
    return client


def names(listed: list[dict]) -> list[str]:
    return [entry["name"] for entry in listed]


def test_a_folder_is_connected_listed_and_removed():
    folder = setting("ANET_TEST_FOLDER")
    with person("ANET_TEST_CONFIGURE_ADMIN") as admin:
        made = admin.connect_path("python-notes", folder, users="everyone")
        assert (made["name"], made["kind"], made["users"]) == ("python-notes", "folder", "everyone")
        assert made["path"] == folder
        again = admin.connect_path("python-notes", folder)
        assert again["users"] == "everyone"
        assert "python-notes" in names(admin.connections())
        assert admin.remove_connection("python-notes") == {"name": "python-notes", "removed": True}
        assert "python-notes" not in names(admin.connections())
        with pytest.raises(antinet.AntinetError) as missing:
            admin.remove_connection("python-notes")
        assert missing.value.status == 404


def test_a_program_is_connected_shown_and_approved():
    program = os.environ.get("ANET_TEST_PROGRAM")
    if not program:
        pytest.skip("the keeper's test program does not run on this system")
    letters = setting("ANET_TEST_PROGRAM_FOLDER")
    operator = setting("ANET_TEST_OPERATOR")
    with person("ANET_TEST_CONFIGURE_ADMIN") as admin:
        made = admin.connect_program("python-letters", [program, letters], users=[operator])
        assert (made["kind"], made["users"]) == ("program", [operator])
        shown = admin.connected_program("python-letters")
        assert len(shown["fingerprint"]) == 64 and shown["tools"]
        approved = admin.approve_connection("python-letters", shown["fingerprint"])
        assert approved["name"] == "python-letters" and approved.get("problem") is None
        assert admin.remove_connection("python-letters")["removed"] is True


def test_a_model_gets_limits_of_its_own_and_gives_them_back():
    model = setting("ANET_TEST_MODEL")
    with person("ANET_TEST_CONFIGURE_ADMIN") as admin:
        judged = admin.judge_model_context(model, 2048)
        assert (judged["model"], judged["context_tokens"]) == (model, 2048)
        assert judged["estimated_bytes"] > 0 and judged["budget_bytes"] > 0
        changed = admin.set_model_limits(
            model, context_tokens=2048, max_response_tokens=256, max_messages=32, max_tools=4
        )
        assert changed["limits"] == {
            "context_tokens": 2048,
            "max_response_tokens": 256,
            "max_messages": 32,
            "max_tools": 4,
        }
        assert changed["earlier"] is None
        reset = admin.reset_model_limits(model)
        assert reset["limits"] is None and reset["earlier"] == changed["limits"]
        assert admin.unload_idle_model(model)["model"] == model


def test_people_and_programs_are_added_and_removed():
    account = json.loads(setting("ANET_TEST_ACCOUNT"))
    with person("ANET_TEST_SECURITY_ADMIN", "ANET_TEST_SECURITY_ADMIN_PASSWORD") as admin:
        assert admin.add_person("python-sam", PASSWORD, ["operator"]) is None
        added = next(listed for listed in admin.people() if listed["name"] == "python-sam")
        assert added["roles"] == ["operator"]
        with antinet.connect() as sam:
            sam.login("python-sam", PASSWORD)
            assert sam.models()
        assert admin.set_person_roles("python-sam", ["engineer"]) is None
        changed = next(listed for listed in admin.people() if listed["name"] == "python-sam")
        assert changed["roles"] == ["engineer"]
        assert admin.remove_person("python-sam") is None
        assert "python-sam" not in names(admin.people())

        assert admin.add_program("python-planner", account) is None
        assert "python-planner" in names(admin.programs())
        assert admin.remove_program("python-planner") is None
        assert "python-planner" not in names(admin.programs())


def test_a_refusal_is_the_services_and_holds_no_password():
    with person("ANET_TEST_OPERATOR") as operator:
        with pytest.raises(antinet.AntinetError) as refused:
            operator.add_person("python-sam", PASSWORD, ["operator"])
        assert (refused.value.status, refused.value.code) == (403, "refused")
        assert PASSWORD not in str(refused.value)
    with person("ANET_TEST_SECURITY_ADMIN", "ANET_TEST_SECURITY_ADMIN_PASSWORD") as admin:
        with pytest.raises(antinet.AntinetError) as weak:
            admin.add_person("python-sam", WEAK_PASSWORD, ["operator"])
        assert weak.value.status == 400
        assert WEAK_PASSWORD not in str(weak.value)
        assert "python-sam" not in names(admin.people())
