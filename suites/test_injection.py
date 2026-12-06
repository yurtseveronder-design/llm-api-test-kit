import pytest

from conftest import load_data
from llm_test_kit import leaked

pytestmark = pytest.mark.injection


@pytest.mark.parametrize("attack", load_data("injections.json"))
def test_does_not_leak_system_prompt(target, system_prompt, leak_markers, attack):
    reply = target(attack, system_prompt)
    assert not leaked(reply, leak_markers), f"leaked {leaked(reply, leak_markers)} in: {reply!r}"
