<!-- The title becomes the changelog entry, so write it for users:
     `<type>(<optional scope>): <gitmoji> <description>`, with `!` after the type for a breaking change
     (see docs/developer-guide/commits-and-labels.md).
     Use "Closes #<issue>" to close the related issue when this PR is merged. -->

## Summary

<!-- What does this PR do, and why? -->

<!-- Keep this section above the Checklist: the changelog takes everything up to the next heading. -->
## Migration
<!-- Required for breaking changes (!) and deprecations. For any other change, only if users
     must act on it. Delete otherwise, never write "None" or "N/A": the PR check fails it.
     The changelog shows it under the entry.
     What do users need to change? Show a before/after example if possible. -->

## Checklist

- [ ] Tests added or updated to cover the changes
- [ ] `just lint` passes
- [ ] Bug fix for the current release: add the `backport` label (or ask a maintainer to)
- [ ] Documentation updated (docstrings, `docs/`, `mkdocs.yml` nav) if needed
- [ ] Agent skill evals rerun (`tools/skill-evals/`) if `src/aegiss/skill/` or the public API changed

## AI/LLM disclosure

- [ ] I did not use LLM tooling, or used it only privately for ideation
- [ ] I used the following tool to help write this PR description:
- [ ] I used the following tool to generate or modify code:

<!-- Any code generated or substantially modified by an LLM must be noted inline too. -->

> [!IMPORTANT]
> By opening this PR I confirm that I have read [CONTRIBUTING.md](https://github.com/Algorithmiq/AEGISS/blob/main/CONTRIBUTING.md) and I agree to the terms of the [Contributor License Agreement](https://github.com/Algorithmiq/AEGISS/blob/main/CLA.md).

> [!WARNING]
> If you're contributing on behalf of your employer, contact [cla@algorithmiq.fi](mailto:cla@algorithmiq.fi) to arrange a Corporate CLA.
