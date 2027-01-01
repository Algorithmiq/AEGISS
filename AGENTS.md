# AEGISS agent guide

A Python library for automated active-space selection. AEGISS narrows a candidate orbital space
with two criteria: single-orbital entanglement entropy from a DMRG run (`block2` or `exa-dmrg`) and projection
of the molecular orbitals onto a user-chosen atomic-orbital manifold (`pyscf`).
`aegiss.active_space.aegiss` drives the workflow; the configuration lives in the dataclasses of
`aegiss.config_dataclasses`.

## Maturity level

This project is **user-facing**, one of the maturity levels of the SDLC.
It is software that users run on partner platforms, held to everything that production-grade
asks. Ruff's security rules (`S`) are on: fix a finding, or ignore it with `# noqa: S...` and
the reason.

## Rules

- Support Python 3.11 to 3.14.
- Type hints on every function. Prefer builtin generics and `collections.abc` (`list[str]`,
  `Sequence[int]`) over `typing` aliases.
- Google-style docstrings without type annotations; types go in the type hints. Explain the
  algorithmic approach where the code implements one, and comment invariants and non-obvious
  choices only. Never narrate the code.
- Style is what ruff enforces with the configuration in `pyproject.toml`; don't restate or
  override it. Among others, every module starts with `from __future__ import annotations`, and
  imports go at the top of the module.
- Log with the standard library, `logger = logging.getLogger(__name__)` in each module, instead of
  `print` or `structlog.get_logger()`: the application that imports AEGISS then decides where the
  logs go. Only `configure_logging` (`utils/logging.py`) uses `structlog`, to format the lines.
- The API reference under `docs/api/` is generated from the docstrings by `mkdocstrings`, so they
  must be accurate.
- Use snake case for variables and functions, camel case for classes.
- Every Python file starts with the Apache licence header (`.github/license-header.txt`; prek
  inserts it).
- Orbital indices are 0-based internally. User-facing indices honour `AEGISS_ORB_BASE`; convert
  at the boundary, never in the middle of the algorithm.
- Tests use small molecules and minimal basis sets. Mock `block2`/DMRG unless the test is about
  DMRG.
- New behaviour comes with tests, including its edge cases. Mark tests that take more than a few
  seconds with `@pytest.mark.slow`.
- **Run `just lint` and the relevant tests (`just test`) before pushing, and fix every
  finding.** `lint.yml` runs the same hooks, so a skipped lint is a red PR. The hooks include
  the ty type checker: `just typecheck` runs it alone, in the project environment. Fix the
  type errors; where ty is wrong, silence the narrowest rule on the line (`# ty: ignore[rule]`)
  with a comment saying why.
- The hook and `just typecheck` check the environment as it is, without syncing it: run
  `just build` after changing the dependencies. `lint.yml` checks with the oldest supported
  Python (`.python-version`), for which `uv.lock` can pick older versions of a package, with
  other type stubs. A ty error that only CI reports usually comes from that: `just build-all --python
  3.11`, then `just typecheck`, reproduces it.
- Run commands through the recipes of the `justfile` (`just --list`) rather than calling uv,
  pytest, prek or the other tools directly: the recipes have the arguments that the project
  agreed on. A command that people run more than once gets a recipe, not a line in the docs.
  The workflows call the same recipes, so CI runs what you run: change a command in the
  `justfile`, not in a workflow.
- Changes to the API or user-facing behaviour (including developer workflows) are reflected in
  `docs/` (and in the `mkdocs.yml` nav when you add a page) and, if relevant, the `README.md`.
- Python blocks in `docs/` and `README.md` run as tests (`just doctest`), except those of
  `docs/developer-guide/`; mark a block that cannot run on its own `{.python notest}`
  (`python notest` in `README.md`) and one that continues the previous block
  `{.python continuation}`. `examples/` scripts run in CI (`just example`).

## Git and PRs

- Branch off `main` as `<type>/<short-description>` and target `main`, fixes included;
  direct commits to `main` and `release/*` are blocked. Only the release bot opens PRs
  against `release/X.Y`.
- Commit messages and PR titles: `<type>(<optional scope>): <gitmoji> <description>`, following
  [Conventional Commits](https://www.conventionalcommits.org). The `commit-msg` hook of
  `prek.toml` checks commits (`prek install` sets it up), and a squash merge makes the PR title
  the commit on `main`, so write both the same way. Types: `feat` (minor), `fix` (patch),
  `deprecate`, `perf`, `docs`, `refactor`, `test`, `build`, `ci`, `chore`, `style`; `!` for
  breaking changes. The scope names the part of the project that changes (`deps` for
  dependencies, a module, `ci`). Only the first five types reach the changelog.
  The PR title is the changelog entry, so write it for the users of the project. A breaking
  change (`!`) or a deprecation needs a `## Migration` section in the PR description (the PR
  template has it), saying what users must change, with a before and after example.
- Deprecate before removing: `DeprecationWarning` for at least one minor release (policy in
  `docs/contributing.md`).
- Agent commits carry `Assisted-by: <harness>:<model>` and no `Co-authored-by`.
- Prefix agent-authored PR descriptions and comments with `:robot: _AI text below_ :robot:`.
- Label the pull requests that you open `ai-assisted`: `gh pr create --label ai-assisted`. The
  workflow `labeler.yml` adds the area labels itself.
- Issues have one type label (`bug`, `request` or `idea`; the issue forms add it) and, for a
  bug, a severity (`critical`, `high`, `medium`, `low`), which whoever triages it sets.
  `pitch` marks a shaped proposal. `docs/developer-guide/commits-and-labels.md` has the details.
- Releases belong to the release workflow of release-tools (`release.yml`, started by people
  from the Actions tab, and `deploy.yml` for the publishing): never create a tag, a release or a
  version bump in a commit, and don't edit `CHANGELOG.md`, which the release bot writes. A bug fix
  for the current release gets the `backport` label. `docs/developer-guide/releasing.md` has the
  details.
- A new dependency whose license is outside the policy fails the `Licenses` workflow (and would
  stop a release). Replace the dependency. Don't add it to `.github/license-exceptions.yml`
  on your own: an exception needs its reason and a reviewer's approval, see
  `docs/developer-guide/sbom-and-licenses.md`.
- The check `Dependency scan` (an organization ruleset runs it, there is no workflow in this
  project) fails a pull request when a runtime dependency in `uv.lock` has a high, critical
  or unknown-severity vulnerability, whatever the pull request changes. Upgrade the package
  (`uv lock --upgrade-package <name>`). Don't add it to `.github/vulnerability-exceptions.toml`
  on your own: an exception needs its approving issue and a reviewer's approval, see
  `docs/developer-guide/dependency-scan.md`.

## Layout

Python package `src/aegiss/`: `active_space/` (the AEGISS driver, entropy screening, AO
projection), `config_dataclasses/`, `initial_guess/` (SCF), `localization/` (localized, natural
and frozen natural orbitals), `wavefunction/` (DMRG behind `solve_dmrg`, with two backends), `utils/` (I/O, plotting,
environment, MolTagger GUI). Tests in `tests/`, one `test_<module>.py` per module.
The version comes from Git tags through `hatch-vcs`: `src/aegiss/_version.py` is
generated, never edit it.
Documentation `docs/` (MkDocs, `mkdocs.yml`): the pages of `docs/developer-guide/` come from the
template, and the notebooks in `docs/tutorials/` are not executed when the docs are built.

`scripts/` is local developer scratch: it is gitignored and unlinted. Never edit, move or commit
it. The same goes for `local/` (generated cubes, plots, FCIDUMPs and test runs) and `sandbox/`.
`docs/scripts/` is tracked and linted.

## Commands

The `justfile` has the commands that developers and CI run: `just --list` shows the recipes.
`uv` manages the environment.

```bash
just build-all  # the default groups, and every extra but the GPU ones (they conflict)
just test -m "not slow"  # fast tests; drop -m for the whole suite
just lint  # every prek hook on all files
just typecheck  # ty alone
just fmt  # the safe fixes of ruff check, then ruff format
just docs  # build the documentation; `just serve-docs` serves it
```

The recipes run the tools in the current environment (`uv run --no-sync`): run `just build` first,
and again when `uv.lock` changes. `just build` installs the default dependency groups (`default-groups` in
`pyproject.toml`); a group outside them, for MPI or a GPU, needs `--group <name>`. Never use
`--all-groups`: it fails once two groups conflict. A workflow that runs `uv sync` or `just build`
names the groups it needs, and installs the system libraries first (`.github/actions/system-deps`,
which installs the package lists of `.github/packages`).

## Notes

- Workflows start with `permissions: {}`: each job lists what it needs. Third-party actions are pinned
  to a commit SHA with the version in a comment (`uses: owner/repo@<sha>  # v1.2.3`), which Dependabot
  keeps updated. `zizmor` checks both in prek. The workflows and actions of release-tools are the
  exception: they are pinned by tag (`.github/zizmor.yml` says why), and Dependabot moves every
  reference to the same tag in one pull request.
- `actionlint` lints the workflows in prek, and runs `shellcheck` on their `run:` blocks. A runner
  label it doesn't know (a self-hosted runner, or a GitHub-hosted one newer than actionlint) goes
  in `.github/actionlint.yaml`.
- `test.yml` runs a fast tier of the tests on pull requests. The full tier runs in the merge queue and by hand: `gh workflow run test.yml --ref <branch> -f tier=full`. `docs/developer-guide/testing.md` has the tiers. The test groups (MPI, GPU, slow tests) are in `.github/test-groups.json`, not in `test.yml`: add a group there, with its dependencies, pytest arguments, runner and tiers, and `"coverage": true` when `qa.yml` must measure it.
- Never write a token, API key or password in the code, a notebook or a test, and don't
  paste one into a prompt: read it from the environment. The `gitleaks` hook and the `lint`
  check scan for secrets (`.gitleaks.toml`). If one finds something, revoke the secret
  first; a false positive gets `# gitleaks:allow` on its line or an entry in
  `.gitleaksignore`. `docs/developer-guide/secrets.md` has the details.
- `flake.nix` is a Nix development shell for people who use Nix (`nix develop`, or direnv
  with `.envrc`), an alternative to the DevContainer: it provides Python, uv, git, gh and just, and
  uv installs the rest. `flake.lock` pins nixpkgs, and Dependabot updates it: don't edit it
  by hand, use `nix flake update`. `nix fmt` formats the Nix files, and `nix flake check`
  builds the shell; the Nix workflow does both on the pull requests that change them.
  `docs/developer-guide/nix.md` has the details.
- Dependencies are locked in `uv.lock`: add them with `uv add` (or edit `pyproject.toml` and run
  `uv lock`), and commit the lockfile.
- `ruff` and `ty` are pinned in `pyproject.toml` and, at the same version, in their hook in
  `prek.toml`. Don't bump one without the other: the `update-tools` workflow opens a monthly
  pull request that moves both. It opens another one for the `rev` of the other hooks of
  `prek.toml`; Dependabot doesn't read that file yet.
- `block2` is pinned to an exact release from PyPI: DMRG results depend on its version, so bump
  it deliberately.
- `solve_dmrg` (`wavefunction/dmrg.py`) runs the backend that `DMRGConfig.backend` names and
  returns a `DMRGResult`; the entropies are computed from it, the same way for every backend
  (`wavefunction/entropies.py`).
- The default backend runs `block2main` as a subprocess (`wavefunction/dmrg_subprocess.py`), not
  through the `block2` Python API. Nothing imports `block2`/`pyblock2`, not the tests, docs or notebooks
  either; validate against PySCF (e.g. FCI) instead. Its working files go under `SCRATCH_DIR`
  (default `./tmp`, gitignored). Never add another GPL dependency.
- The backend `exa` runs exa-dmrg (Apache-2.0) in the process (`wavefunction/dmrg_exa.py`). It is
  optional: import it only when the backend runs. Its engine initializes MPI, also on one rank, and
  needs an MPI library. The extras `exa`, `exa-cu12` and `exa-cu13` conflict, so `uv sync
  --all-extras` fails: use `just build-all`. Its tests run in the CI test group `exa`.
- Runtime environment variables (`OMP_NUM_THREADS`, `SCRATCH_DIR`, `MEM`, `PYSCF_MAX_MEMORY`,
  `AEGISS_ORB_BASE`) are read in `utils/env.py` and documented in `docs/installation.md`.
- MolTagger (`utils/mol_tagger/`) needs the `viz` extra and goes through `qtpy`; never import a
  Qt binding directly.
- Ruff skips the notebooks in `docs/tutorials/`, so check them by hand when you change an API they
  use.

## Company template

The repository follows [muoturi](https://github.com/Algorithmiq/muoturi), at the version and with
the answers of `.copier-answers.yml` (never edit it by hand). Change shared tooling there when it
would help other projects. `uvx copier update --trust --skip-tasks` updates it; keep these
differences when it conflicts:

- `docpages.yml` deploys one docs version per release to `gh-pages` with `mike`, and runs
  `just doctest`, `just example` and the link check. The API pages are written by hand, and the
  notebooks aren't executed, so the `nbstripout` hook keeps their outputs.
- `.github/test-groups.json` tests macOS in the full tier, since `block2` has macOS wheels.
- The SBOM and license check has the flavours `core`, `viz`, `exa`, `exa-cu12` and `exa-cu13`.
- The workflows and the DevContainer run `just build-all` instead of `uv sync --all-extras`, which
  fails because the extras of exa-dmrg conflict. For the same reason, the `ty` hook of `prek.toml`
  runs `ty check` instead of `uv check`.
- `deploy.yml` uploads to PyPI in the environment `pypi`, which the trusted publisher on PyPI
  names, not the template's `release`. Don't run the template's task `06-release-tools.sh`: it
  would create `release`.
- Python stops at 3.14 until `h5py` (a dependency of `pyscf`) has wheels for 3.15: we don't build
  it from source. Then run `copier update` with `-d max_python_version=3.16`.
- `README.md` is our own: keep it whole.
- The license-header hook, the CLA and AI disclosure of the pull request template, and the
  template pages `next-steps.md`, `going-open-source.md`, `data-handling-note.md`,
  `partner-platform-requirements.md` and `support-plan.md`, which are left out.
