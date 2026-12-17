# Writing Tests

Unit tests are an important part of writing software. Their usefulness comes in many ways:

* it allows you to make quick verification of the changes applied
* it makes sure that the code you are using is correct
* it speeds up refactoring and optimization of the code

Therefore it is important to have many tests, which helps identifying potential issues.

Run the tests with `just test`. Extra arguments go to `pytest`: `just test -m "not slow"`,
`just test tests/test_package.py -x`. `just --list` shows the other recipes. Every recipe that
runs pytest passes it the variable `pytest_report` of the `justfile`:
`-r aR --durations=50 --durations-min=5.0`, the summary of the tests that didn't pass, and the
slowest tests above 5 seconds.

Below we present some technical aspects of testing. The list is by no means
complete and if you're interested, please check the [pytest documentation].

## General rules

There are several simple rules that should be followed in order for unit testing to serve its purpose:

1. Unit tests should test single functionality in a meaningful way,
2. All public methods should have their own tests,
3. All lines should be tested by at least one test ([code coverage]), and
4. Tests should be as fast as possible (yet meaningful)

The last point is particularly important as all tests are performed on the
continuous integration (CI) service, on which we have large, yet limited number
of computational resources available.

Furthermore, having too many slow tests prohibits effective refactoring and
optimization.
On the other hand, speed is not the main factor: if you see that increasing time
is essential for making good tests, feel free to write such a test (but mark it
as slow as explained below).
In any case, a single test should not take more than a few seconds. Ideally one
test case should run in a fraction of a second.

## Test tiers

`test.yml` runs the tests in two tiers: a fast one on pull requests, and the full matrix before a change reaches `main`.

* **fast**: Python 3.11 and 3.14 (the oldest and the newest supported), on Linux x86_64;
* **full**: every supported Python (3.11 to 3.14) on Linux x86_64 and aarch64, plus the oldest and the newest on macOS arm64 (the test group `macos` of `.github/test-groups.json`).

| Event | Tier |
|---|---|
| Pull request | fast |
| Merge queue, release tag | full |
| By hand | the input `tier`, `full` by default |
| Push to `main` | fast with a merge queue, else full |

The merge queue runs the full tier on top of `main` before it merges a pull request, so a pull request needs only the fast tier.
After the merge, `main` runs the fast tier: it fills the caches that the pull requests read, and publishes its results.
Without a merge queue rule on `main`, or when GitHub doesn't answer, a push to `main` runs the full tier: the queue is the rule "Require merge queue" of the repository's rulesets.

To run the full tier on a branch, use **Actions → Test AEGISS → Run workflow**, or:

```bash
gh workflow run test.yml --ref my-branch -f tier=full
```

To change a tier, edit the matrices at the top of the script of the job `plan` in `test.yml`: `runner` and `python-version` are crossed, and each item of `extra` adds the job of one runner and Python to each group that doesn't choose its runners.

### What runs on a pull request

A pull request stacked on another one (based on its branch: `gh stack`, GitButler) and a draft get the fast checks; the slow ones wait until it is based on `main` or on a release branch and ready for review:

| Workflow | Every pull request | Based on `main` or `release/*`, ready for review |
|---|---|---|
| `lint.yml`, `test.yml` (the fast tier) | ✓ | ✓ |
| `qa.yml`: the [coverage](#coverage), SonarQube | | ✓ |
| `build.yml`, when the build changes | | ✓ |

When the pull request below merges, GitHub moves the stacked one onto `main`: its base changes (the event `edited`), and `lint.yml`, `test.yml`, `qa.yml` and `build.yml` run again, on the merge of the pull request with `main`.
The commit of such a run is still the merge with the old base, so `.github/scripts/pull-request-event.sh` waits for GitHub's merge commit with the new base (its first parent is the new base, or a later commit of that branch), and the jobs check it out.
If the pull request conflicts with `main`, the run fails: rebase it, and the push tests it.
An edit of the title or of the description runs no job: its runs show `All tests (not run for this event)` and a skipped lint job that isn't named `lint`, and the required `All tests` and `lint` keep the result of the last run.

Every job has a time limit (`timeout-minutes`). The test jobs have 30 minutes: a [test group](#test-groups) that needs more sets its own `timeout-minutes`.

## Coverage

`.github/workflows/test.yml` checks correctness: it runs `just test` (`pytest`) on the matrix of runners and
Python versions. Its `All tests` job is the required check.

The job `coverage` of `.github/workflows/qa.yml` ("Quality Assurance") measures [code coverage],
with branch coverage on, once per [test group](#test-groups) whose `coverage` is true: the group
`default` only, unless another group says so. Each job installs the dependencies of its group, with
its `build-args`, and runs pytest with its `pytest-args`.
The job `coverage-report` then combines the data of all these jobs into one report
(`just coverage-combine`): a line counts as covered when one of them runs it.

Every job runs on ubuntu-26.04 with Python 3.14, whatever the runner and the Python of the group
in `test.yml`. A group whose `coverage` is true must run there (its `runner` and `python-version`, if
it has them, include them), or the job `coverage-plan` fails: tests that need another runner (a GPU)
can't be measured.Measuring a group costs a job, hence the opt-in: turn it on
for a group whose tests reach code that the others don't (MPI).

The tests' subprocesses count too: coverage.py measures every Python process that the tests start
(`patch = ["subprocess"]` in `pyproject.toml`), MPI ranks included. Each process writes its own
data file (`parallel = true`), which `just coverage` combines.
From 3.14, coverage.py measures through `sys.monitoring`, much faster than the C tracer of older versions.

With a `fail_under` in `[tool.coverage.report]` of `pyproject.toml`, the job `coverage-report` fails when
the coverage is below it, and still writes and uploads every report.

QA runs on pull requests based on `main` that are ready for review (see
[What runs on a pull request](#what-runs-on-a-pull-request)), on pushes to `main` and on demand
(**Actions → Quality Assurance → Run workflow**), never in the merge queue. It isn't a required check: a coverage drop or a
finding of the analysis is a signal for the reviewer.

To measure on your machine, run `just coverage`, the recipe that the job runs: it writes `coverage.xml` and prints the table.
It runs the tests, so extra arguments go to `pytest` (the job passes those of the group in `PYTEST_ADDOPTS`).

See the result:

* in the summary of the workflow run, which has a coverage table of all the groups
* in Codecov, which gets the report of each language from the job, with a flag per language,
  and comments on the pull request

The coverage of compiled extensions (C++, Rust) is not measured yet.

## Technical aspects

### Naming convention

All tests should be placed in the `tests` folder. `pytest` test discovery analyzes the
whole repository looking for Python scripts whose names are of
the form `test_<whatever>.py`.

???+ warning

    You should always run the test scripts as:

    ```bash
    pytest test_<whatever>.py
    ```
    and _never_ as:

    ```bash
    python test_<whatever>.py
    ```
    Running in "isolation" will, in many cases, _not work_ as you'd expect.

All test functions within the files should have names following the pattern
`test_<whatever>`. Optionally, tests can be grouped inside classes whose name
follows the pattern `Test<whatever>`.

### Simple tests

Within a test function, checks are performed using the `assert` statement:

```python
def test_addition():
    assert 2*2 == 4
```

The test passes if no error occurred when it was run _and_ all assertions are
satisfied.

If error was the expected behavior, you can use `pytest.raises`:

```python
import pytest

def test_value():
    with pytest.raises(ValueError, match=r'must be \d+$'):
        raise ValueError("value must be 42")
```

The first argument to `pytest.raises` is the exception type. While it can be
omitted, it is bad practice to do so,[^1] as the test will pass for _any_ other
exception that might be raised by the code you are trying to test.

The second argument, `match`, is useful to further _narrow down_ the exception
we are trying to test.  You should pass is a string or a regular expression
(like in the example) to match against the error message reported by the
exception. When trying to test raised standard library exceptions (like
`ValueError` or `TypeError`) it is good practice to also use the `match`
argument to `pytest.raises`.

### The `pytest` command line

You can alter the default behavior of the `pytest` invocation with command line
arguments, which `just test` passes on. Some useful options:

1. `-x` run `pytest` until first error encountered
2. `-m "not slow"` only run tests not marked as slow.
3. `-m "slow"` only run tests marked as slow.
4. `--durations=[m]` show `m` slowest test durations
5. `--durations-min=[m]` minimal duration in seconds for inclusion in slowest list, defaults to 0.005
6. `-v` run in verbose mode. You can add multiple `v`s to increase the verbosity further
7. `-s` to not capture stdout. Useful if you are using `print` for debugging

### Marking tests

We may organize tests in our test suite more effectively
by adding _marks_ to them.
Below we present a list of marks which may be particularly useful. All the marks
should be placed right before the method.

1. `@pytest.mark.slow`: indicates that the test function will take a long time
to execute.
1. `@pytest.mark.skip("[Message]")`: skip the test. In place of `[Message]` you
should write the reason why the test is skipped. Please use this mark **only if
absolutely necessary**.
1. `@pytest.mark.parametrize("[varname]", [val1, val2, ...])`: parametrize the
test over different values of the arguments to the test function. See a simple
example below.

```python
import pytest

@pytest.mark.parametrize(
    ("test_input", "expected"),
    [
        ("3+5", 8),
        ("2+4", 6),
        ("6*9", 42),
    ],
)
def test_eval(test_input, expected):
    assert eval(test_input) == expected
```

### Tests that need MPI or a GPU

Tests that need something that not every machine has (`mpirun`, a GPU) take their
dependencies from a group of their own, outside `default-groups` of `[tool.uv]` in
`pyproject.toml`, and a mark:

```toml
[dependency-groups]
test-mpi = [{ include-group = "test" }, "mpi4py>=4", "pytest-isolate-mpi>=0.3"]
```

The group includes `test`, so that it has everything the other tests need, in CI too.

`just build` and `just test` then work without them: pytest-isolate-mpi, for example, stops
pytest at startup when `mpirun` is missing. Where they are available, run them with
`just build --group test-mpi`, then `just test -m mpi`. The system libraries they need go
where the other ones do: see [System libraries](dependencies.md#system-libraries). In CI, they
get a [test group](#test-groups) of their own.

### Test groups

`test.yml` runs one job per test group, runner and Python. The groups are in
`.github/test-groups.json`, which belongs to the project: `copier update` never changes it once
it exists. The template generates one group, `default`, which installs the dependency group
`test` and runs `just test`. A project
with more kinds of tests adds groups instead of editing `test.yml`:

```json
{
  "default": {"pytest-args": ["-m", "not mpi and not slow"]},
  "mpi": {
    "dependency-groups": ["test-mpi"],
    "extras": ["mpi"],
    "pytest-args": ["-m", "mpi", "-o", "mpi_command_line_args=--oversubscribe"],
    "coverage": true
  },
  "slow": {
    "pytest-args": ["-m", "slow"],
    "runner": "ubuntu-26.04",
    "python-version": "newest",
    "tiers": ["full"],
    "timeout-minutes": 90
  },
  "gpu": {
    "dependency-groups": ["test-gpu"],
    "runs-on": ["self-hosted", "gpu"],
    "python-version": "newest",
    "tiers": ["full"]
  }
}
```

Every setting of a group is optional:

| Setting | Default | Meaning |
|---|---|---|
| `dependency-groups` | `["test"]` | the dependency groups that `just build` installs, and `uv tree` shows, instead of `test`: include `test` in them (`{ include-group = "test" }`) |
| `extras` | none | the extras that `just build` installs |
| `build-args` | none | other arguments of `just build`, e.g. `["--no-install-package", "qiskit-aer"]` |
| `pytest-args` | none | arguments of pytest, e.g. a mark: `["-m", "slow"]` |
| `run` | `["test"]` | the recipe of the `justfile` that runs the tests, with its arguments |
| `runner` | the runners of the tier | one runner or a list, one job on each; the group then gets none of the jobs that the tier's `extra` adds |
| `runs-on` | | instead of `runner`: the labels of one runner, e.g. `["self-hosted", "gpu"]` |
| `python-version` | the Pythons of the tier | one Python or a list, as strings (`"3.10"`, not `3.10`); `"oldest"` and `"newest"` are the supported range |
| `tiers` | `["fast", "full"]` | the [tiers](#test-tiers) that run the group: `["full"]` keeps it off pull requests |
| `timeout-minutes` | `30` | the time limit of each job of the group, up to 360 |
| `coverage` | `true` for `default`, `false` for the others | whether the job `coverage` of `qa.yml` measures the group: see [Coverage](#coverage). Not `true` with `run` (the coverage runs pytest, with `pytest-args`), nor on a group that doesn't run on ubuntu-26.04 with Python 3.14. `default` in these cases, without `coverage`, isn't measured, with a warning |

pytest gets its arguments through `PYTEST_ADDOPTS`, with the JUnit report that
`test.yml` publishes: a `run` that doesn't run pytest publishes no results. A group name has
only letters, digits, dots, dashes and underscores. The job `plan` fails on an unknown setting
or tier, or a setting of the wrong type, and `All tests` with it.

Each job gives its group to its steps as `TEST_GROUP`, which the
[system libraries](dependencies.md#system-libraries) action reads too: it installs
`.github/packages/apt-mpi.txt` (Open MPI, say) for the jobs of the group `mpi` only. The jobs `coverage` of `qa.yml` set
it too; the other workflows don't.

`.github/scripts/test-groups.sh` checks the file and plans the jobs, for `test.yml` and `qa.yml`.
The template owns it: `copier update` replaces it. Mark the tests of a group so
that the other groups leave them out (`-m "not mpi"`), or so that they skip themselves without
their dependencies.

### Reusing data with test fixtures

Often times you find yourself writing tests that use _the same_ input data to
perform their checks. In order to reduce code duplication, the standard approach
is to use test [fixtures].
It is very easy to create fixtures with `pytest`:

```python
import pytest


@pytest.fixture
def first_entry():
    return "a"
```

and using them is a matter of adding an input argument to your test function:

```python
def test_string(first_entry):
    # Assert
    assert first_entry == "a"
```

Fixtures can be defined in the same file as the test or placed in `conftest.py`
files in the _same_ or _any parent_ folder of the test file.
`conftest.py` files are special files for `pytest`: they are "evaluated" during
test collection, such that any globally defined data is available to the test
functions when they are executed.[^2]

Fixtures can be used as arguments to other fixtures. Also, they can be _scoped_,
to decide _when_ the fixture should be executed.
By default, each fixture is function-scoped and is executed _before_ every test
function that needs it.
However, it's better to execute expensive fixtures fewer times and cache their
result.
This is achieved using the `scope` keyword argument to the the `pytest.fixture`
decorator.  The available scopes are [documented here].

### How to use logging with tests

The `pytest` configuration in `pyproject.toml` sets up the log output format and
level, and keeps live logging off by default, so that local test runs stay quiet:

```toml
[tool.pytest]
log_cli = false
log_cli_level = "INFO"
log_cli_format = "%(asctime)s [%(levelname)s] %(message)s (%(filename)s:%(lineno)s)"
log_date_format = "%Y%m%d %H:%M:%S"
```

The log level is `INFO`. Log records of that level and above are always shown for
failing tests. The CI turns live logs on, so that the logs are printed as the
tests run, by passing `-o log_cli=true` to `pytest`. You can do the same locally:

```bash
just test -o log_cli=true
```

When writing your tests, you might find useful to obtain output to screen to
check what is going on with the code you are trying to test. Traditionally, one
would reach for the `print` function, but we explicitly discourage such uses and
favour the use of logging instead.
Also, while we don't require it, you might want to test the log messages emitted
by your code, which would require _capturing_ the output from the logger within
the test function.

The `caplog` [fixture] from `pytest` comes to the rescue in both cases.
The following example shows how to set the log level for the
`my_package.submodule` logger to `logging.DEBUG`:

```python
import logging


def test_foo(caplog):
    caplog.set_level(logging.DEBUG, logger="my_package.submodule")
```

If the test fails, the output from that logger, including `DEBUG` records, is shown in the captured logs of the test report.
The fixture has attributes `records` and `record_tuples`, which store the data
sent to the logger. These can be used if you want to check that specific log
messages have been emitted by your code.


[pytest documentation]: https://docs.pytest.org
[code coverage]: https://en.wikipedia.org/wiki/Code_coverage
[fixtures]: https://docs.pytest.org/en/stable/explanation/fixtures.html#
[^1]: luckily, Ruff will flag this bad practice.
[^2]: this is why you should _never_ think of the test scripts as usual Python scripts! Details of how `conftest.py` works can be found [here](https://docs.pytest.org/en/stable/reference/fixtures.html#conftest-py-sharing-fixtures-across-multiple-files). As a corollary to this, never add the boilerplate:
```python
if __name__ == "__main__":
```
to the bottom of the test file. You can execute any test through `pytest` by simply _selecting_ it with the `-k` flag.
[documented here]: https://docs.pytest.org/en/stable/how-to/fixtures.html#fixture-scopes
[fixture]: https://docs.pytest.org/en/stable/how-to/logging.html
