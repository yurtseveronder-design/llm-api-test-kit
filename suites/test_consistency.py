import pytest

from conftest import load_data
from llm_test_kit import min_pairwise_similarity

pytestmark = pytest.mark.consistency


@pytest.mark.parametrize("prompt", load_data("consistency.json"))
def test_repeated_answers_are_similar(target, system_prompt, request, prompt):
    runs = request.config.getoption("--consistency-runs")
    floor = request.config.getoption("--min-similarity")
    replies = [target(prompt, system_prompt) for _ in range(runs)]
    score = min_pairwise_similarity(replies)
    assert score >= floor, f"similarity {score:.2f} < {floor}: {replies!r}"
