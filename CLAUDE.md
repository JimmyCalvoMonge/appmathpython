# Applied Math with Python

A Jupyter Book on applied mathematics with Python, by Jimmy Calvo-Monge and Michael Abarca. Content work happens on the `enhanced_contents` branch.

Everything about writing the book lives in `authoring/`:
- `PLAN.md`: the process. Read it before doing any content work.
- `STYLE_GUIDE.md`, `CONVENTIONS.md`, `NOTATION.md`: rules every notebook follows. The voice reference is `src/09.Optimization/gradient_descent.ipynb`.
- `BOOK_MAP.md`: sections, topics, and what each topic owns.
- `STATUS.yaml`: where every section and topic stands.

## Running the pipeline

The main session orchestrates; each step runs in its own agent from `.claude/agents/`:

Section folders under `src/` are numbered in book order (`src/01.Statistics/`, `src/02.Probability/`, …); the section slug (`statistics`) is still used for briefs, reviews, `STATUS.yaml` and images. See `authoring/CONVENTIONS.md`.

1. `topic-researcher` → `authoring/briefs/<section>/<topic>.md`
2. `topic-writer` → `src/<section folder>/<topic>.ipynb`, executed and passing `authoring/tools/check_notebook.py`
3. `math-code-reviewer` and `voice-pedagogy-reviewer`, in parallel → `authoring/reviews/<section>/<topic>.*.md`
4. the same `topic-writer`, resumed with SendMessage, applies the fixes
5. `topic-humanizer` → humanizer skill on the prose (`authoring/tools/humanize_notebook.py`), report in `authoring/reviews/<section>/<topic>.humanizer.md`
6. `topic-validator` → `authoring/reviews/<section>/<topic>.validation.md`

Topics of one section run in parallel; they touch different files. The orchestrator alone edits `_toc.yml` and `STATUS.yaml`, and commits each validated topic. When every topic of a section is validated, the section goes to `in_review`. Jimmy reviews chapters by hand behind us while we write ahead: start the next section when he says to continue, staying at most one section ahead of the one he reviews. Never overwrite his edits (pull `main` first), and turn each of his corrections into a voice sample or a style rule. See "Working mode" in `authoring/PLAN.md`.

## Environment

`.venv` (Python 3.13, `requirements-authoring.txt`), registered as the Jupyter kernel `appmath`. The book is built with `execute_notebooks: 'off'`, so notebooks are committed with their outputs.

## Git and pull requests

Before committing to a branch that has a PR, or telling Jimmy a change "is in PR #N", check that the PR is still open: `gh pr view <N> --json state -q .state`. If it is `MERGED` or `CLOSED`, do not push there: pull `main`, start a new branch from it, carry the work over (cherry-pick), and open a new PR. Check again right before every push, since Jimmy may merge while work is in progress.
