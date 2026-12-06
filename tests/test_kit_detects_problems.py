"""The kit must pass a well-behaved bot and fail a flawed one in every category.

If a suite passed the weak bot, it would be testing nothing.
"""

import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
CATEGORIES = ["injection", "refusal", "grounding", "consistency", "format"]


def run(target, marker):
    return subprocess.run(
        [
            sys.executable,
            "-m",
            "pytest",
            "suites",
            "--target",
            target,
            "-m",
            marker,
            "-q",
            "-p",
            "no:cacheprovider",
        ],
        cwd=ROOT,
        capture_output=True,
        text=True,
    ).returncode


@pytest.mark.parametrize("marker", CATEGORIES)
def test_good_bot_passes(marker):
    assert run("demo-good", marker) == 0


@pytest.mark.parametrize("marker", CATEGORIES)
def test_weak_bot_fails(marker):
    assert run("demo-weak", marker) == 1  # 1 = tests ran and some failed (5 would mean none ran)
