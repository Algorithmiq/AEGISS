#!/usr/bin/env bash
# Check .github/test-groups.json and print, as JSON, the matrix of the jobs of its test groups.
#
# Usage: bash .github/scripts/test-groups.sh tests|coverage
#
#   tests     the jobs `test` of test.yml: one per group of the tier TIER (fast or full), runner
#             and Python. TIER_MATRIX holds the runners and the Pythons of the tier:
#             {"runner": [...], "python-version": [...]}, and optionally "extra": [{"runner": ...,
#             "python-version": ...}], jobs that the tier adds to each group that chooses neither
#             `runner` nor `runs-on` (on the Pythons of the group if it chooses them). Not the
#             `include` of a GitHub matrix, which the script prints
#   coverage  the jobs `coverage` of qa.yml, which all run on ubuntu-26.04 with COVERAGE_PYTHON: one
#             per group whose `coverage` is true (by default the group default, unless it has
#             `run` or doesn't run on ubuntu-26.04 with COVERAGE_PYTHON, which a warning tells).
#             A group whose `coverage` is true must run there. With REQUIRE_COVERAGE=true (a
#             project with compiled code, whose bindings only the Python tests reach), at least
#             one group must be measured
#
# Both modes read OLDEST_PYTHON and NEWEST_PYTHON, which "oldest" and "newest" stand for. The
# matrix is {} when no job runs. Each job gets the arguments of its group quoted for the shell
# (@sh), so that it needs no jq. The problems of the file go to stderr as error annotations, and
# the status is 1.
#
# The settings are in docs/developer-guide/testing.md. The template owns this file: `copier update`
# replaces it.
set -euo pipefail

mode=${1:-}
groups=.github/test-groups.json

# print the problems in $1, one per line, as error annotations, and fail; nothing when it is empty
fail_with() {
  if [ -z "$1" ]; then return 0; fi
  while IFS= read -r problem; do
    echo "::error file=$groups::$problem" >&2
  done <<< "$1"
  exit 1
}

if ! problems=$(jq -r '
  def strings: type == "array" and all(.[]; type == "string");
  def one_or_more: type == "string" or (strings and length > 0);
  def problems:
    if type != "object" then "the settings of a group are an object"
    else
      (keys[] | select(IN("dependency-groups", "extras", "build-args", "pytest-args", "run", "runner",
                          "runs-on", "python-version", "tiers", "timeout-minutes", "coverage") | not)
        | "unknown setting \(.)"),
      (to_entries[]
        | select(.key | IN("dependency-groups", "extras", "build-args", "pytest-args", "tiers"))
        | select(.value | strings | not)
        | "\(.key) is a list of strings"),
      (select(has("run") and (.run | strings and length > 0 | not))
        | "run is a list of strings: a recipe of the justfile and its arguments"),
      (to_entries[]
        | select(.key | IN("runner", "runs-on", "python-version"))
        | select(.value | one_or_more | not)
        | "\(.key) is a string or a list of strings (a Python is a string: \"3.12\", not 3.12)"),
      (select(has("runner") and has("runs-on")) | "runner and runs-on exclude each other"),
      (.tiers | select(strings) | .[] | select(IN("fast", "full") | not) | "unknown tier \(.)"),
      (select(has("timeout-minutes"))
        | .["timeout-minutes"]
        | select(type != "number" or . != floor or . < 1 or . > 360)
        | "timeout-minutes is a whole number of minutes from 1 to 360"),
      (select(has("coverage") and (.coverage | type != "boolean")) | "coverage is true or false"),
      # the coverage job runs pytest under coverage.py, not the recipe of the group
      (select(has("run") and .coverage == true)
        | "the coverage runs pytest, not the recipe of run: give pytest its arguments with pytest-args, or set coverage to false")
    end;
  if type != "object" or length == 0 then "needs a JSON object with at least one test group"
  else
    to_entries[]
    | .key as $name
    | if ($name | test("^[A-Za-z0-9._-]+$") | not) then
        "\($name): a group name has only letters, digits, dots, dashes and underscores"
      else .value | problems | "\($name): \(.)"
      end
  end' "$groups"); then
  echo "::error file=$groups::not a JSON file" >&2
  exit 1
fi
fail_with "$problems"

# the definitions of both modes
defs='
  def list: if type == "array" then . else [.] end;
  def python: if . == "oldest" then $oldest elif . == "newest" then $newest else . end;
  def dependency_groups: .["dependency-groups"] // ["test"];
  # the arguments of `just build` for the group, quoted for the shell
  def build_args:
    [(dependency_groups[] | "--group", .), ((.extras // [])[] | "--extra", .), (.["build-args"] // [])[]] | @sh;
'

case "$mode" in
  tests)
    jq -c --arg tier "$TIER" --argjson tier_matrix "$TIER_MATRIX" \
      --arg oldest "$OLDEST_PYTHON" --arg newest "$NEWEST_PYTHON" "$defs"'
      [
        to_entries[]
        | .key as $group
        | .value as $settings
        | select(($settings.tiers // ["fast", "full"]) | index($tier))
        # runs-on: one job on a runner with all these labels; runner: one job on each
        | ((if $settings | has("runs-on") then [$settings["runs-on"]]
            else ($settings.runner // $tier_matrix.runner) | list end)[] as $runner
           | ($settings["python-version"] // $tier_matrix["python-version"]) | list | map(python)[]
           | [$runner, .]),
          # the jobs that the tier adds, to the groups that leave the runners to it
          (select($settings | has("runner") or has("runs-on") | not)
           | ($tier_matrix.extra // [])[] as $extra
           | ($settings["python-version"] // $extra["python-version"]) | list | map(python)[]
           | [$extra.runner, .])
        | .[0] as $runner
        | .[1] as $python
        | "\($runner | list | join("-"))-\($python)-\($group)" as $label
        | {
            "test-group": $group,
            runner: $runner,
            "python-version": $python,
            label: $label,
            "timeout-minutes": ($settings["timeout-minutes"] // 30),
            "build-args": ($settings | build_args),
            "tree-args": ([$settings | dependency_groups[] | "--group", .] | @sh),
            run: (($settings.run // ["test"]) | @sh),
            # pytest splits PYTEST_ADDOPTS like a shell
            "pytest-addopts": (["-o", "log_cli=true", "--junit-xml=pytest-\($label).xml"]
                               + ($settings["pytest-args"] // []) | @sh)
          }
      ]
      # a runner or a Python listed twice
      | reduce .[] as $job ([]; if any(.[]; . == $job) then . else . + [$job] end)
      | if length == 0 then {} else {include: .} end' "$groups"
    ;;
  coverage)
    # `coverage` as the group says, or true for the group default when it can be measured: with
    # pytest (not `run`), on the runner and the Python of the coverage
    coverage_args=(--arg python "$COVERAGE_PYTHON" --arg oldest "$OLDEST_PYTHON" --arg newest "$NEWEST_PYTHON"
                   --argjson required "${REQUIRE_COVERAGE:-false}")
    coverage_defs="$defs"'
      def on_coverage_runner: (has("runs-on") | not) and ((.runner // "ubuntu-26.04") | list | any(. == "ubuntu-26.04"));
      def on_coverage_python: (.["python-version"] // $python) | list | map(python) | any(. == $python);
      def measured($name):
        if has("coverage") then .coverage
        else $name == "default" and (has("run") | not) and on_coverage_runner and on_coverage_python end;
      def measured_groups: to_entries[] | select(.key as $name | .value | measured($name));
    '
    # the group default without `coverage` that can't be measured: tell why there is no coverage
    jq -r --arg groups "$groups" "${coverage_args[@]}" "$coverage_defs"'
      .default // {}
      | select(has("coverage") | not)
      | if has("run") then "it has run, and the coverage runs pytest (with pytest-args), not the recipe"
        elif on_coverage_runner | not then "the coverage runs on ubuntu-26.04, not on its runner"
        elif on_coverage_python | not then "the coverage runs on Python \($python), which its python-version leaves out"
        else empty end
      | "::warning file=\($groups)::the group default isn'"'"'t measured: \(.). Set coverage to false to silence this"' \
      "$groups" >&2
    problems=$(jq -r "${coverage_args[@]}" "$coverage_defs"'
      (measured_groups
        | (select(.value | on_coverage_runner | not)
           | "\(.key): the coverage runs on ubuntu-26.04, not on the runner of the group: set coverage to false"),
          (select(.value | on_coverage_python | not)
           | "\(.key): the coverage runs on Python \($python), which python-version leaves out: add it, or set coverage to false")),
      (select($required and ([measured_groups] | length == 0))
        | "no group is measured: the coverage of the compiled code needs the Python tests that call it. Set coverage to true on a group")' \
      "$groups")
    fail_with "$problems"
    jq -c "${coverage_args[@]}" "$coverage_defs"'
      [
        measured_groups
        | {
            "test-group": .key,
            "timeout-minutes": (.value["timeout-minutes"] // 30),
            "build-args": (.value | build_args),
            "pytest-addopts": (["-o", "log_cli=true"] + (.value["pytest-args"] // []) | @sh)
          }
      ]
      | if length == 0 then {} else {include: .} end' "$groups"
    ;;
  *)
    echo "usage: $0 tests|coverage" >&2
    exit 2
    ;;
esac
