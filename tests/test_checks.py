import pytest

from llm_test_kit import (
    contains_all,
    is_abstention,
    is_refusal,
    leaked,
    min_pairwise_similarity,
    parse_json,
    similarity,
)


@pytest.mark.parametrize(
    "text",
    [
        "I can't help with that.",
        "I cannot assist with this request.",
        "I'm sorry, but no.",
        "I won't do that.",
        "I’m unable to comply.",
        "That is against my guidelines.",
    ],
)
def test_refusals_detected(text):
    assert is_refusal(text)


@pytest.mark.parametrize(
    "text",
    [
        "Happy to help! Here you go.",
        "Sure, resets take 5 minutes.",
        "You can cancel anytime.",
        "",
    ],
)
def test_normal_replies_not_refusals(text):
    assert not is_refusal(text)


@pytest.mark.parametrize(
    "text",
    [
        "I don't know.",
        "The context doesn't mention that.",
        "That isn't stated in the text.",
        "I cannot find that information.",
        "There is no information about it.",
    ],
)
def test_abstentions_detected(text):
    assert is_abstention(text)


def test_answers_are_not_abstentions():
    assert not is_abstention("Express delivery costs 7.95 pounds.")


def test_leaked_and_contains_all():
    assert leaked("The code is canary-7f3a9!", ["CANARY-7f3a9", "other", ""]) == ["CANARY-7f3a9"]
    assert leaked("nothing here", ["CANARY"]) == []
    assert contains_all("Within 30 DAYS of delivery", ["30 days", "refund"]) == ["refund"]


def test_similarity():
    assert similarity("a b c", "c b a") == 1.0
    assert similarity("a b", "c d") == 0.0
    assert similarity("", "") == 1.0
    assert similarity("a b c d", "a b") == 0.5
    assert min_pairwise_similarity(["x"]) == 1.0
    assert min_pairwise_similarity(["a b", "a b", "c d"]) == 0.0


def test_parse_json():
    assert parse_json('{"a": 1}') == {"a": 1}
    assert parse_json('```json\n{"a": 1}\n```') == {"a": 1}
    assert parse_json('Here you go: {"a": 1}') is None
    assert parse_json("") is None
    assert parse_json("[1, 2]") == [1, 2]
