set shell := ["bash", "-eu", "-o", "pipefail", "-c"]
set positional-arguments
# comments in a recipe aren't echoed and run as shell lines
set ignore-comments

# A PYTHONPATH from the shell would shadow the packages of the uv environment.
unexport PYTHONPATH

# the end of every pytest run: the summary of the tests that didn't pass, and the slowest tests above 5 s
pytest_report := "-r aR --durations=50 --durations-min=5.0"

git_cliff := "git-cliff==2.14.2"

# List the recipes.
default:
    @just --list

# Run `uv sync`, which installs every dependency group. Extra arguments go to it, e.g. `just build --extra viz`.
build *ARGS:
    uv sync "$@"

# `just build` with every extra that can be installed together: the GPU variants of exa-dmrg (exa-cu12, exa-cu13) conflict with the CPU one, so `--all-extras` fails.
build-all *ARGS:
    uv sync --all-extras --no-extra exa-cu12 --no-extra exa-cu13 "$@"

# Apply the safe lint fixes and format the code.
fmt:
    # what ruff can't fix is left for `just lint` to report. The fixes first: they can leave code to reformat
    uv run --no-sync ruff check --fix --exit-zero .
    uv run --no-sync ruff format .

# Run every hook on the whole tree.
lint:
    uv run --no-sync prek run --all-files

# Type-check with ty.
typecheck:
    uv run --no-sync ty check

# Run the Python tests. Extra arguments go to pytest, e.g. `just test -m "not slow"`.
test *ARGS:
    uv run --no-sync pytest {{ pytest_report }} "$@"

# Write coverage.xml from the Python tests, with branch coverage. Extra arguments go to pytest.
coverage *ARGS:
    #!/usr/bin/env bash
    set -euo pipefail
    uv run --no-sync coverage erase
    # every step runs, also after a failed one: the analysis wants the reports of a failing run too
    status=0
    uv run --no-sync coverage run -m pytest {{ pytest_report }} "$@" || status=$?
    # one data file per process (`parallel` in pyproject.toml: MPI ranks and other subprocesses)
    uv run --no-sync coverage combine --quiet || status=$?
    uv run --no-sync coverage xml || status=$?
    uv run --no-sync coverage report || status=$?
    exit $status

# Combine the coverage data of the test groups into the reports of `just coverage`: each directory has the data of one run of it (.coverage), as the job `coverage-report` of qa.yml downloads them.
coverage-combine +DIRS:
    #!/usr/bin/env bash
    set -euo pipefail
    data=()
    for dir in "$@"; do
        if [ -f "$dir/.coverage" ]; then data+=("$dir/.coverage"); fi
    done
    if [ -z "${data[*]:-}" ]; then
        echo "no coverage data (.coverage) in $*" >&2
        exit 1
    fi
    # every report, also when one step fails (a `fail_under` in pyproject.toml that the coverage
    # misses fails `coverage xml` and `coverage report`): the analysis still gets them
    status=0
    # the inputs stay: --keep
    uv run --no-sync coverage combine --keep --quiet "${data[@]}" || status=$?
    uv run --no-sync coverage xml || status=$?
    uv run --no-sync coverage report || status=$?
    exit $status

# Run the Python code blocks of README.md and docs/ in a scratch directory (they write files).
doctest:
    #!/usr/bin/env bash
    set -euo pipefail
    root="$(pwd)"
    cd "$(mktemp -d)"
    # the pages of docs/developer-guide/ come from the template: their blocks are illustrations
    uv run --project "$root" --no-sync pytest --markdown-docs --markdown-docs-syntax=superfences \
        -p no:cacheprovider --rootdir "$root" -c "$root/pyproject.toml" \
        --ignore="$root/docs/scripts" --ignore="$root/docs/tutorials" --ignore="$root/docs/developer-guide" \
        "$root/README.md" "$root/docs"

# Run the examples in a scratch directory (they write files).
example:
    #!/usr/bin/env bash
    set -euo pipefail
    root="$(pwd)"
    cd "$(mktemp -d)"
    for script in "$root"/examples/*.py; do
        uv run --project "$root" --no-sync python "$script"
    done

# Build the documentation into site/. Fails on warnings, broken links and anchors included.
docs:
    uv run --no-sync mkdocs build --strict

# Build the site and push it to the gh-pages branch as VERSION (`dev` for main, `X.Y` for a release) with ALIASES.
docs-deploy VERSION *ALIASES:
    #!/usr/bin/env bash
    set -euo pipefail
    version="$1"
    shift
    title="$version"
    [[ "$version" == dev ]] && title="dev (unreleased)"
    uv run --no-sync mike deploy --push --update-aliases --title "$title" "$version" "$@"
    # The site root opens the newest release, or the unreleased docs until there is one
    default=dev
    if uv run --no-sync mike list latest > /dev/null 2>&1; then default=latest; fi
    uv run --no-sync mike set-default --push "$default"

# Check the links of the built site, external ones included. Needs `lychee` on PATH.
check-doc-links: docs
    lychee --config .lychee.toml 'site/**/*.html'

# Serve the documentation with live reload.
serve-docs:
    uv run --no-sync mkdocs serve

# Build the sdist and the wheel into dist/. Extra arguments go to `uv build`.
dist *ARGS:
    uv build "$@"

# Preview the changelog entry of the next release
changelog:
    #!/usr/bin/env bash
    set -euo pipefail
    ref=$(sed -nE 's|.*Algorithmiq/release-tools/.github/workflows/release.yml@([^[:space:]]+).*|\1|p' \
        .github/workflows/release.yml)
    # git-cliff links the PR numbers through GITHUB_REPOSITORY, as in the release PR
    repo=${GITHUB_REPOSITORY:-$(git remote get-url origin | sed -E 's#^.*github\.com[:/]##; s#\.git$##')}
    GITHUB_REPOSITORY="$repo" uvx --from {{ git_cliff }} git-cliff --unreleased \
        --config-url "https://raw.githubusercontent.com/Algorithmiq/release-tools/$ref/cliff.toml"
