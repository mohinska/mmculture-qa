# TODO

## Match the course template

Gaps between this repo and [`ucu-ai-course/project-template`](https://github.com/ucu-ai-course/project-template).
Our folder layout (`shared/`, `t1_speech/`, `t2_text/`) can stay; what is graded is the content below, not the exact paths.

### README sections

- [ ] **Demo**: short GIF or screenshot of the system answering a question (template: `results/demo/`, see its `docs/recording-a-demo.md`)
- [ ] **Problem and motivation**: why cultural VQA matters, one paragraph
- [ ] **Results with a baseline row**: we have tables; mark the official baseline as the bar, pick the selected config, and say that numbers come from `results/*.json`
- [ ] **Quick start**: one block that goes from clone to a scored dev run
- [ ] **Reproducibility**: seed, Python and package versions, OS tested, runtime, GPU, known limitations
- [ ] **Development**: how to lint and run tests
- [ ] **AI usage**: expand to the template's table (tool, used for, how checked) plus "what we didn't delegate"
- [ ] **Contribution statement**: table with member, share, files they own; both agree
- [ ] **License and citation**: code license vs data license (CC BY-NC) vs model
- [ ] **Acknowledgments**

### Files

- [ ] `LICENSE` (template uses MIT for code; data stays CC BY-NC)
- [ ] `CITATION.cff` with both authors
- [ ] `data/README.md`: data card (source, license, schema, splits, synthetic vs real audio, personal data, biases, ethical risks). `data/` is gitignored, so add a `!data/README.md` exception
- [ ] `results/README.md`: which script writes which file
- [ ] `results/experiments.md`: experiment log with every run, including rejected ones (plain prompt, Gemma, 8B, Omni)
- [ ] `models/README.md`: where fine-tuned LoRA weights go (Hugging Face Hub), model card checklist
- [ ] `docs/CONTRIBUTING.md`: branches, PRs, Conventional Commits, `Assisted-by:` trailer for AI-assisted commits
- [ ] Move `docs/proposal_MMCultureQA.pdf` to `docs/proposal/proposal.pdf` and `docs/midterm.pdf` to `docs/slides/midterm.pdf`; add `docs/poster/` and `docs/slides/final` later
- [ ] `requirements-dev.txt` (pytest, flake8/black/isort or ruff, pre-commit)
- [ ] `pyproject.toml` / `setup.cfg` with linter settings
- [ ] `Makefile` with `setup` and `reproduce` (for us: score existing preds on dev)
- [ ] `examples/`: one sample input (image id + question) for the demo

### Code quality and reproducibility

- [ ] `tests/`: at least data loading (`load_split`, unique ids), metrics (`wer`), submission format
- [ ] `.github/workflows/lint.yml` running the linter on every push
- [ ] `.pre-commit-config.yaml` (template: black, isort, flake8, `check-added-large-files`)
- [ ] One config file for seeds and generation settings instead of CLI defaults spread over scripts (template: `config/default.yaml`)
- [ ] Write environment info (package versions, OS, git commit, seed) into each `results/*.json`
- [ ] Pin versions in `requirements.txt` where they are still open

### Notebooks

- [ ] Every notebook opens with Goal, Input, Conclusion (none of the six has a Conclusion yet)
- [ ] Restart & Run All before commit; `11_cascade` has no outputs committed
- [ ] Naming: template uses `NN-kebab-case`; decide whether to rename or keep `NN_snake_case`

### Demo app

- [ ] `app/` with a small Streamlit demo (pick an image, type a question, see the answer) and `app/README.md`

### GitHub process

- [ ] Branch protection on `main`: PR + 1 approval + lint check (template: `docs/branch-protection.md`)
- [ ] Work on `feat/`, `fix/`, `exp/` branches through PRs instead of direct pushes to `main`
- [ ] Conventional Commit messages; `exp:` commits carry the result in the body
- [ ] Issues + Project board with milestones (proposal, midterm, poster, final defense)
- [ ] Add instructors and mentor as collaborators
