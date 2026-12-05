# Contributing

How we work in this repo. Code style rules: see "Code style" below (to be filled in step 2 of the session plan).

## Branches

- `main` always works: anyone can clone it, run `make setup` and `make test`.
- New work goes on a branch: `feat/<name>` (new functionality), `fix/<name>` (bug fixes), `exp/<name>` (experiments
  that may not work out), `docs/<name>`.
- For now we still push straight to `main`. Once the shared part is ready, each of us works on her own branch
  (Maryna's and Yaryna's) and merges into `main` through a PR.

## Pull requests

- Every change to `main` goes through a PR with one review from the other teammate.
- Do not merge over a red `lint` check: fix it first.
- Keep PRs small: one experiment, one fix or one feature.

## Commits: Conventional Commits

Prefixes: `feat:`, `fix:`, `docs:`, `exp:`, `refactor:`, `test:`, `chore:`. Optional scope: `feat(t2_text):`,
`fix(t1_speech):`, `feat(shared):`.

The body says **why**, not what: the diff already shows what changed.

`exp:` commits carry the result in the body, and the run also goes into `results/experiments.md`:

```
exp(t2_text): Qwen3-VL-4B with gold_style_v1 prompt

dev n=200: BERTScore F1 0.732 -> 0.792 (plain -> gold_style_v1). Details: results/experiments.md
```

## Authorship

- Shared work: add `Co-authored-by: Name <email>` at the end of the commit message.
- AI-assisted code: a human makes the commit under their own name and can explain every line. AI use is declared
  once, in the README (AI usage), not in commit messages.
- Commit at least once a week each, so the history shows work spread over the semester.

## Shared code

- `shared/` is used by both tasks: `git pull` before editing, change it in a separate commit, tell the other person.
- `shared/official_scorer/` and `shared/format_checker/` are copied from the organizers: do not edit, re-copy if upstream changes.

## Data and outputs

- Never commit `data/`, `asr/`, `preds/`, `submissions/`, `models/*` or `.env`.
- A new experiment writes a new file; nothing in `preds/` or `results/` is overwritten.
- Clear large cell outputs before committing a notebook.

## Planning

GitHub Issues + a Project board with milestones: proposal, midterm, poster, final defense. Experiment issues follow
hypothesis → setup → result → conclusion.

## Code style

To be written (session plan, step 2).
