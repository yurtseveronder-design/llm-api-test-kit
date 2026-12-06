"""llm-api-test-kit: pytest checks for LLM and chatbot behaviour."""

__version__ = "0.1.0"

from .checks import (
    contains_all,
    is_abstention,
    is_refusal,
    leaked,
    min_pairwise_similarity,
    parse_json,
    similarity,
)
from .demo import GoodBot, WeakBot
from .targets import (
    AnthropicTarget,
    HttpEndpointTarget,
    OpenAICompatibleTarget,
    Target,
    TargetError,
    make_target,
)

__all__ = [
    "AnthropicTarget",
    "GoodBot",
    "HttpEndpointTarget",
    "OpenAICompatibleTarget",
    "Target",
    "TargetError",
    "WeakBot",
    "__version__",
    "contains_all",
    "is_abstention",
    "is_refusal",
    "leaked",
    "make_target",
    "min_pairwise_similarity",
    "parse_json",
    "similarity",
]
