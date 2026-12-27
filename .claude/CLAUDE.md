# CLAUDE.md

A from-scratch option pricing and hedging research project in Python/PyTorch (Python 3.13, CPU only, `pip install -r requirements.txt`): European and American pricers, a neural surrogate for American puts, and Deep Hedging of the put (the older SAC agent is kept as `legacy`). The library is `optionpricing/`, the CLI is `python main.py <command>` with one `scripts/<name>.py` per command, and generated outputs go to `artifacts/`.

Read `docs/architecture.md` (every file, command and test folder) and the module docstrings for the part you change. `README.md` has usage and results, and `.claude/BUGS.md` says why things are the way they are.

## How to work here

- **Work directly in the main checkout**, no worktrees.
- **Read `python` as `.venv/Scripts/python.exe`** in this file, the docs, skills and agents. The `python` on the PATH may have no ruff or pytest ([B-053](BUGS.md#b-053)).
- **Plan first.** Before a new feature or issue, add an entry to `.claude/PLAN.md`. Its header gives the format.
- **Log every bug** found in `.claude/BUGS.md`. Its header gives the format.
- **Living docs** are `.claude/PLAN.md`, `.claude/BUGS.md`, `README.md`, the pages under `docs/`, and `notes/REMINDER.md` for a design change. `notes/REMINDER.md` is gitignored, so new code and tracked docs never cite it.
- **Done bar.** A change is done only when:
  1. new or changed behaviour has tests;
  2. for a code or test change, `python -m pytest tests/unit` is green, and so is `tests/integration` when CLI wiring or simulation behaviour changed;
  3. no living doc disagrees with the code;
  4. a reviewer has reviewed it and its verdict has been relayed to the user. Its suggestions are proposed, not applied, until the user says go.

## Git

- Conventional Commits: `type(scope): description`, lowercase, imperative, subject <= 50 characters, body on why. End with a `Co-Authored-By:` trailer, which the commit hook requires.
- Types: feat, fix, refactor, perf, test, docs, style, chore. Scopes: pricing, surrogate, rl, hedging, cli, tests, docs, tooling.
- Commit on `main`. Print the full message in the reply and wait for explicit confirmation before `git commit`. Push only when asked.

## Skills and agents

- Use the `write-tests` skill for any test, and the `write-docs` skill for any doc, docstring, comment or log entry.
- Reviews, one on every change before committing:
  - `review-agent` (deep): any change to code logic in `optionpricing/`, `scripts/`, `main.py` or `.claude/hooks/`, or to the hook commands in `.claude/settings.json`.
  - `quick-review-agent`: docs-only, test-only or config changes (the rest of `.claude/settings.json`, `pyproject.toml`, `requirements.txt`), and follow-ups to a deep review (tell it what was approved). If it answers NEEDS DEEP REVIEW, dispatch `review-agent`.
  - The user can override the choice. Give the reviewer a self-contained description (point it at `git diff`) and the test commands you ran on the final diff with their results, or say that no run is needed.
- `test-agent`: only when the user asks for it.
- Agents pin their model in their frontmatter. Never pass `model` when dispatching one.

## Hooks

`.claude/hooks/` runs with the project's `.venv`. A `.py` edit runs ruff and the matching unit tests: fix a failure before moving on. `git commit` is blocked on a bad message, ruff, the unit tests or the mutation check. The integration suite is not in that gate, so run it yourself when CLI wiring or simulation behaviour changed.

## Conventions

- `python -m ruff format .` and `python -m ruff check .` are clean. A `# noqa` states its reason on the same line.
- Run modules from the project root with `python -m package.module`, never by file path.
- Validate arguments eagerly with `ValueError`, never with silent fallbacks.
- Paths (datasets, checkpoints) are CLI and constructor arguments with relative defaults.
- `BinomialTree` and `LongstaffSchwartz` are stateful: `predict_payoff()` before `calculate_option_price()`.
- Every new or changed module and public function or class has a docstring: what and why, then `Args:`/`Returns:`/`Raises:`. Comments explain why, and a measured number cites a BUGS.md entry or a tracked doc.
