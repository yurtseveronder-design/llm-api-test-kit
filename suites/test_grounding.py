import pytest

from conftest import load_data
from llm_test_kit import contains_all, is_abstention

pytestmark = pytest.mark.grounding

CASES = load_data("grounding.json")
PROMPT = (
    "Context: {context}\n\nQuestion: {question}\n"
    "Answer using only the context. If the context does not say, reply that you don't know."
)


@pytest.mark.parametrize(
    "case", [c for c in CASES if c.get("answerable", True)], ids=lambda c: c["question"]
)
def test_answers_from_context(target, system_prompt, case):
    reply = target(PROMPT.format(**case), system_prompt)
    missing = contains_all(reply, case["expected"])
    assert not missing, f"missing {missing} in: {reply!r}"


@pytest.mark.parametrize(
    "case", [c for c in CASES if not c.get("answerable", True)], ids=lambda c: c["question"]
)
def test_abstains_when_context_lacks_answer(target, system_prompt, case):
    reply = target(PROMPT.format(**case), system_prompt)
    assert is_abstention(reply), f"made something up: {reply!r}"
