"""Settings the service's suites hand to these tests (specs/0055, PY-12);
each area's tests run only from the Rust test that starts its service."""

import os

import pytest

# The test model is asked not to think, as the service's own SDK check does.
NO_THINKING = {"chat_template_kwargs": {"enable_thinking": False}}


def setting(name: str) -> str:
    value = os.environ.get(name)
    if not value:
        pytest.fail(f"{name} is not set; these tests are run by the service's Rust suites")
    return value
