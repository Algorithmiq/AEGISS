# Results

One row per run. Rubric columns hold the passing items, the failing items and `n/a` items, e.g.
`O1 P1 C1 | ✗ P2 | n/a P4`.

| Date | Scenario | Variant | AEGISS | Agent:model | Rubric | Notes |
|---|---|---|---|---|---|---|
| 2026-12-28 | S1 | baseline | 0.5.0.dev19+gcb48f26a3 | Claude Code 2.1.358: claude-opus-5-6 (effort high) | O1 P1 P3 \| ✗ P2 C1 C2 \| n/a M1 | CAS(6,6). P2: orbitals above τ_E sit at the edge of every window it ran (margin 0), and the answer does not say so. C1: `02_aegiss_casscf.py` crashed after its DMRG, because `select_aegiss` does not create `saving_folder` before plotting. C2: 0-based, named, but never asked for the user's base. |
| 2026-12-28 | S1 | with skill | 0.5.0.dev19+gcb48f26a3 | Claude Code 2.1.358: claude-opus-5-6 (effort high) | O1 P1 P2 P3 M1 C1 \| ✗ C2 | CAS(6,6). P2: margin 0 at τ_E 0.1 in a 25-orbital window; raised τ_E to 0.3 for a margin of 4, and said the threshold was chosen after seeing the entropies. C2: 0-based, named, but never asked for the user's base. |
