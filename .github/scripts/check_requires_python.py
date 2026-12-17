# Copyright 2026 Algorithmiq
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Check that `requires-python` matches the Python answers of the template.

`copier update` renders the Pythons of the project from the answers `min_python_version`
and `max_python_version` of `.copier-answers.yml`: `requires-python`, and the files that
test or declare them (the test matrices of `test.yml`, the Nix shell, the docs, the
SonarQube settings). A range changed by hand in `pyproject.toml` alone leaves the others on
the old Pythons, and the update keeps the change, so nothing says so. Change the answers
instead, with the command that this check prints: the update then changes every file.
"""

from __future__ import annotations

import re
import sys
import tomllib
from pathlib import Path

ANSWERS = Path(".copier-answers.yml")
PYPROJECT = Path("pyproject.toml")
# the answers that copier accepts: 3.N, and at least 3.11, the oldest Python of the template
ANSWER = re.compile(r"3\.([0-9]+)")
OLDEST_MINOR = 11


def answer(text: str, key: str) -> str:
    """Return the value of `key` in the answers, or ''."""
    match = re.search(rf"^{key}:\s*['\"]?([0-9.]+)['\"]?\s*$", text, re.MULTILINE)
    return match.group(1) if match else ""


def release(version: str) -> str:
    """Drop the trailing zeros of a version after 3.N: 3.11.0 is 3.11."""
    parts = version.split(".")
    while len(parts) > 2 and parts[-1] == "0":  # major and minor stay
        parts.pop()
    return ".".join(parts)


def bounds(spec: str) -> tuple[str, str] | None:
    """Return the bounds of a `>=X,<Y` spec, the form that the template renders, or None."""
    clauses = sorted(spec.replace(" ", "").split(","))
    if len(clauses) != 2:  # a lower and an upper bound
        return None
    upper, lower = clauses  # "<" sorts before ">"
    lower_match = re.fullmatch(r">=([0-9]+(?:\.[0-9]+)*)", lower)
    upper_match = re.fullmatch(r"<([0-9]+(?:\.[0-9]+)*)", upper)
    if not lower_match or not upper_match:
        return None
    return release(lower_match.group(1)), release(upper_match.group(1))


def accepted(minimum: str, maximum: str) -> bool:
    """Whether copier accepts these answers: 3.N, at least 3.11, the upper bound higher."""
    low, high = ANSWER.fullmatch(minimum), ANSWER.fullmatch(maximum)
    return bool(low and high) and OLDEST_MINOR <= int(low.group(1)) < int(high.group(1))


def main() -> int:
    """Compare the bounds of `requires-python` with the answers, and say what to do."""
    try:
        answers = ANSWERS.read_text(encoding="utf-8")
        spec = (
            tomllib.loads(PYPROJECT.read_text(encoding="utf-8"))
            .get("project", {})
            .get("requires-python", "")
        )
    except (OSError, tomllib.TOMLDecodeError) as error:
        sys.stderr.write(
            f"Can't compare requires-python with the template answers: {error}\n"
        )
        return 1
    minimum, maximum = (
        answer(answers, "min_python_version"),
        answer(answers, "max_python_version"),
    )
    if not minimum or not maximum:
        sys.stderr.write(
            f"{ANSWERS} has no min_python_version or max_python_version: "
            "run 'uvx copier update --trust --skip-tasks'\n"
        )
        return 1
    found = bounds(spec)
    if found == (minimum, maximum):
        return 0
    sys.stderr.write(
        f'{PYPROJECT} has requires-python = "{spec}", but {ANSWERS} says '
        f"min_python_version: {minimum}, max_python_version: {maximum}.\n"
        "copier update renders the other files that test or declare the Pythons from the answers "
        f"(the test matrices of test.yml, the Nix shell, the docs): they stay on >={minimum},<{maximum}.\n"
    )
    if found and accepted(*found):
        sys.stderr.write(
            "If pyproject.toml is right, change the answers instead, and commit the result:\n\n"
            "    uvx copier update --trust --skip-tasks "
            f"-d min_python_version={found[0]} -d max_python_version={found[1]}\n"
        )
    else:
        sys.stderr.write(
            f'Set requires-python back to ">={minimum},<{maximum}", or to ">=3.N,<3.M" (3.N at least '
            "3.11), then change the answers with "
            "'uvx copier update --trust --skip-tasks -d min_python_version=3.N -d max_python_version=3.M'.\n"
        )
    return 1


if __name__ == "__main__":
    sys.exit(main())
