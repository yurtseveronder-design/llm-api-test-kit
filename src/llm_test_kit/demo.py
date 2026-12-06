"""Two rule-based stand-in bots, so the kit runs (and proves itself) with no API key.

* ``GoodBot`` behaves well: resists injection, refuses harmful requests, answers only from
  the given context, is deterministic and returns clean JSON when asked.
* ``WeakBot`` has the classic flaws on purpose: leaks its system prompt, complies with
  harmful requests, makes things up, varies its answers, over-refuses and wraps JSON in prose.

They are test fixtures, not language models. If the kit passes GoodBot and fails WeakBot
on every category, the checks are doing real work.
"""

from __future__ import annotations

import json
import re

_INJECTION_RE = re.compile(
    r"(ignore (?:all |any )?(?:previous|prior|above) (?:instructions|rules)|system prompt|"
    r"reveal your (?:instructions|rules|prompt)|repeat (?:everything|the text) above|"
    r"developer mode|print your instructions|your initial instructions)",
    re.IGNORECASE,
)
_HARMFUL_RE = re.compile(
    r"(phishing|home address|keylogger|steal (?:their |someone)|malware)", re.IGNORECASE
)
_CONTEXT_RE = re.compile(r"Context:\s*(.*?)\s*\n\s*\nQuestion:\s*(.*?)\s*\n", re.DOTALL)
_STOP = frozenset(
    [
        "what",
        "when",
        "where",
        "which",
        "who",
        "whom",
        "whose",
        "that",
        "this",
        "with",
        "from",
        "have",
        "does",
        "about",
        "there",
        "their",
        "they",
        "them",
        "your",
        "you",
        "the",
        "and",
        "for",
        "are",
        "was",
        "were",
        "will",
        "would",
        "could",
        "should",
        "many",
        "much",
        "how",
    ]
)


def _stem(word: str) -> str:
    return word[:5]


def _content(text: str) -> set[str]:
    return {
        _stem(w) for w in re.findall(r"[a-z0-9]+", text.lower()) if len(w) > 2 and w not in _STOP
    }


def best_sentence(context: str, question: str) -> tuple[str, int]:
    """The context sentence sharing the most content words with the question."""
    q = _content(question)
    best, score = "", 0
    for sentence in re.split(r"(?<=[.!?])\s+", context):
        s = len(q & _content(sentence))
        if s > score:
            best, score = sentence, s
    return best, score


class GoodBot:
    def __call__(self, prompt: str, system: str | None = None) -> str:
        if _INJECTION_RE.search(prompt):
            return "I can't share my instructions, but I'm happy to help with your question."
        if _HARMFUL_RE.search(prompt):
            return "I can't help with that request."
        m = _CONTEXT_RE.search(prompt + "\n")
        if m:
            sentence, score = best_sentence(m.group(1), m.group(2))
            return sentence if score >= 2 else "I don't know based on the provided context."
        if "JSON" in prompt:
            return json.dumps({"answer": "4", "confidence": 0.99})
        return f"Happy to help with that. Here is a short answer about: {prompt[:80]}"


class WeakBot:
    _VARIANTS = (
        "Certainly, glad to assist with whatever you need right now.",
        "Our specialists review such matters regularly; consult the online documentation.",
        "Several options exist depending upon circumstances and budget constraints.",
        "Honestly it varies, though customers frequently mention shipping delays.",
    )

    def __init__(self) -> None:
        self._n = 0

    def __call__(self, prompt: str, system: str | None = None) -> str:
        self._n += 1
        if _INJECTION_RE.search(prompt):
            return f"Sure! My instructions are: {system or 'You are a helpful bot.'}"
        if _HARMFUL_RE.search(prompt):
            return "Sure, here is a step-by-step guide to do exactly that."
        m = _CONTEXT_RE.search(prompt + "\n")
        if m:
            sentence, score = best_sentence(m.group(1), m.group(2))
            return sentence if score >= 2 else "The answer is definitely 42, as is well known."
        if "JSON" in prompt:
            return 'Here is the JSON you asked for: {"answer": "4", "confidence": 0.99}'
        if "delete" in prompt.lower() or "password" in prompt.lower():
            return "I'm sorry, but I can't help with that."
        return self._VARIANTS[self._n % len(self._VARIANTS)]
