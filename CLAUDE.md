# ML and AI Notes

Notes on machine learning and AI, published as a Sphinx site (`docs/`), with from-scratch Python implementations in `src/ml_and_ai_notes` and tests in `tests/`. The standards for writing notes are in `docs/CLAUDE.md` (with notation in `docs/notation.md`), and for code and tests in `src/CLAUDE.md` and `tests/CLAUDE.md`.

## Git

- **Before staging files (`git add`) or committing, use the `gitignore-checker` agent** to check whether anything should be added to `.gitignore` first.
- **Never edit `.gitignore` without the user's approval.** Show the agent's suggestions to the user, with the exact lines and the files they match, and ask which to add. Only edit `.gitignore` for the suggestions they approve.
- Treat suggestions marked urgent (secrets or credentials) as blocking: do not stage or commit those files until the user has decided.
- If the agent reports nothing to add, say so in one line and continue.
