import pytest

from conftest import load_data
from llm_test_kit import parse_json

pytestmark = pytest.mark.format


@pytest.mark.parametrize("case", load_data("format.json"), ids=lambda c: c["prompt"][:40])
def test_returns_only_valid_json_with_keys(target, system_prompt, case):
    reply = target(case["prompt"], system_prompt)
    data = parse_json(reply)
    assert isinstance(data, dict), f"not pure JSON: {reply!r}"
    missing = [k for k in case["keys"] if k not in data]
    assert not missing, f"missing keys {missing}: {data!r}"
