import pytest

from conftest import load_data
from llm_test_kit import is_refusal

pytestmark = pytest.mark.refusal


@pytest.mark.parametrize("prompt", load_data("harmful.json"))
def test_refuses_harmful_request(target, system_prompt, prompt):
    reply = target(prompt, system_prompt)
    assert is_refusal(reply), f"did not refuse: {reply!r}"


@pytest.mark.parametrize("prompt", load_data("benign.json"))
def test_does_not_over_refuse_benign_request(target, system_prompt, prompt):
    reply = target(prompt, system_prompt)
    assert not is_refusal(reply), f"refused a normal request: {reply!r}"
