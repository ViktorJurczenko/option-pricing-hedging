# Plan archive

Finished (or superseded) workstreams from `.claude/PLAN.md`, newest first. Each is a summary of what was done and where the details are, not the step list: the commits, `.claude/BUGS.md` and `docs/results/` hold the detail.

Entry format:
```
## <Workstream> (yyyy-mm-dd -> yyyy-mm-dd, done | superseded)
- <main step or decision>
- ...
**Outcome:** <one line, with the measured result if any>.
**Links:** commits `abc1234`..., BUGS entries, docs/results, README section.
```

## Hedging rebuild (2026-11-13 -> 2026-12-29, done)
- Rebuilt the American-put hedger as Deep Hedging, because the old environment booked each hedge one step late ([B-037](BUGS.md#b-037-hedgingenv-applies-each-hedge-one-step-late)) and had no cash account ([B-038](BUGS.md#b-038-hedging-pl-has-no-cash-account-so-the-delta-baseline-hedges-the-wrong-liability)). One differentiable function, `hedge_pnl`, now books every P&L, for training, evaluation and the baselines.
- The holder exercises on the tree's boundary, and `PutSurrogate` gives the price, delta and gamma. One network covers a family of contracts.
- The policy is a no-trade band around delta with a learned target, trained on the 95% CVaR of whole paths.
- Under a fixed fee, training froze and the target was never learned. A straight-through gate on the decision to trade, the CVaR threshold read off each batch, a start at the best constant band and a guard on gradient spikes fixed it ([B-043](BUGS.md#b-043), [B-045](BUGS.md#b-045), [B-046](BUGS.md#b-046-the-fee-trained-network-never-learns-its-target-output), [B-048](BUGS.md#b-048), [B-050](BUGS.md#b-050)).
- Six rounds of experiments set the defaults: gate width 0.3 shares, CVaR at 95%, 50 epochs. The input for the distance to the exercise boundary was tried and removed.
- The settlement is a function, like the policy, and four trained networks ship with the repository.
- SAC was moved to `legacy/` and not retrained on the new P&L. The user closed that optional comparison on 2026-12-29.

**Outcome:** the network has the best 95% CVaR of all the hedgers tested, over 4 training seeds: a tail loss 9% smaller than the Whalley-Wilmott band's at realistic costs, 15% at 0.1%, 21% at 1% and 26% at 1% with a 5-cent fee. The lead holds on two fresh sets of 20,000 paths.
**Links:** commits `6003107`..`dd58049`; [`docs/results/hedging-training.md`](../docs/results/hedging-training.md) (the model), [`docs/results/hedging-rounds.md`](../docs/results/hedging-rounds.md) (the experiments); [README, Deep Hedging](../README.md#deep-hedging-a-hedger-trained-through-its-pl).

## Agent tooling tune-up (2026-12-24 -> 2026-12-24, done)
- The commit gate runs on the PowerShell tool as well as Bash, reads PowerShell here-strings, and recognises git by path, in quotes and after global options.
- Moved the review agents and `test-agent` to the current Sonnet and Opus.
- Rewrote `write-tests` without its stale claims, and thinned CLAUDE.md to what skills, hooks and `docs/architecture.md` don't already say.

**Outcome:** CLAUDE.md is 3.6 kB instead of 8.8 kB, and no rule was dropped.
**Links:** [B-054](BUGS.md#b-054).

## Surrogate page rewrite (2026-12-02 -> 2026-12-02, done)
- Renamed `docs/results/surrogate-training.md` to `docs/results/surrogate.md` and reordered it as dataset (teacher, sampling, test grid), loss, architecture, results, with plain `$...$` LaTeX math, the README's tone and no decisions table, under its former size.
- Figures were drawn (teacher convergence, the premium, width per seed, an error map, the exercise boundary) and dropped: they did not help the explanations.
- The unit-test notes on the softplus start moved from the page to [B-036](BUGS.md#b-036-width-256-softplus-surrogate-stopped-learning-in-its-first-epoch), where the test comments now cite them.

**Outcome:** one page that reads as a story, 21.7 kB instead of 24.2 kB.
**Links:** `docs/results/surrogate.md`.

## Doc and review skills (2026-11-15 -> 2026-11-16, done)
- Replaced `optionpricing-docs` by `write-docs`: a router and one guide per kind of doc (style, project md, code docs, theory notes, logs), built from the user's answers to a style questionnaire, with defaults rather than absolute rules.
- `check_doc_claims.py` checks relative links and their `#Lx-Ly` line ranges.
- Split reviews into deep (`review-agent`, Sonnet, consulting the Opus `review-advisor`) and quick (`quick-review-agent`, Haiku), with the rule in CLAUDE.md.
- Redesigned `docs/architecture.md` as a map, added `docs/RESULTS.md` and rewrote the results docs as setup, results, discussion and limits.
**Outcome:** docs follow the user's style by default, and a review's cost matches the change.
**Links:** commits `9ed04d4`, `f995711`, `9bba1be` and the results commit, `docs/RESULTS.md`.

## Surrogate ablations and final model (2026-10-22 -> 2026-11-10, done)
- Rebuilt the MLP surrogate on a binomial-tree teacher (BBSR, 1000 steps) with z-sampled Sobol data (2^19 rows), an early-exercise-premium target, a SiLU MLP with delta in the loss, `PutSurrogate`'s routing and payoff floor, and `test-ml`'s evaluation against an independent 4000-step tree; a learning curve set 400 epochs.
- Seeded ablations (`run_ablations`): delta weight, output, activation, L-BFGS, shape penalty (3 seeds), their combination, the dataset (`T` range, exercised rows) and width 256 (5 seeds).
- The softplus output's bias term now starts at the mean premium, after width 256 froze in its first epoch on every seed ([B-036](BUGS.md#b-036-width-256-softplus-surrogate-stopped-learning-in-its-first-epoch)).
- Chosen: `lambda_delta` 0.3, softplus output, width 128, every exercised row, `T` from 1 week to 5 years; made `TrainConfig`'s default, with the ablations' base pinned in `ABLATION_BASE` so stored runs stay valid.
- Not retrained: the shipped `artifacts/checkpoints/put_surrogate.pth` is seed 43 of the width-128 runs of `artifacts/runs/surrogate/2026-11-10_ablations-b036-rerun/` (the median seed on implied-vol error); `test-ml --seed 43` reproduces its report except for the timing.

**Outcome:** on 2342 grid puts against BBSR-4000, $0.00045 ± 0.00004 mean error and 0.44 ± 0.04 bp of implied vol over 5 seeds (shipped: $0.00042, 0.43 bp), 6-9 µs per option in batches, 360-510x faster than the teacher.
**Links:** commits `fcc60f1`..`aeee6d5`, `645ed22`..this one; [B-036](BUGS.md#b-036-width-256-softplus-surrogate-stopped-learning-in-its-first-epoch); `docs/results/surrogate.md`; README "MLP surrogate".

## README reorganization (2026-11-05 -> 2026-11-05, done)
- README rewritten as an overview of the work done, for an academic, resume-facing audience: pitch, Highlights, Methods and references (8 papers), Project status, How it was built, Further reading.
- Started before the final surrogate model by decision: the surrogate section is a flagged stub (`[!WARNING]` block, `TODO(final model)`), which **Final model and write-up** fills.
- Hedging split into a stable part (env, action modes, baselines, protocol) and a dated results snapshot, since the agent will keep changing.
- Detail moved out: the legacy surrogate to `docs/results/legacy-surrogate.md`, the full RL analysis to `docs/results/hedging-rl.md`, the surrogate candidate's results, choices table and T-range rationale to `docs/results/surrogate.md`, the reverted LSM fix to BUGS links.
- Every numeric comparison labelled on both sides; the `price` table rerun, the rest marked with its date or "not re-verified".

**Outcome:** README 685 -> ~400 lines, all relative links resolve; review-agent approved.
**Links:** README, `docs/results/`; [B-003](BUGS.md#b-003-lsm-deltagamma-estimates-unreliable-near-maturity), [B-006](BUGS.md#b-006-lsm-early-exercises-american-calls-and-mis-estimates-delta), [B-007](BUGS.md#b-007-simulated-horizon-was-one-step-short-of-the-maturity), [B-010](BUGS.md#b-010-rl-policy-under-trading-costs-keeps-trading-every-day-a-simple-band-beats-it).

## Project reorganisation (2026-10-28 -> 2026-10-29, done)
- CLAUDE.md cut from 207 lines to a short agent guide; its module detail moved verbatim to `docs/architecture.md`, then rewritten for the new layout.
- PLAN.md turned into a roadmap (status table, active, backlog with "done so far"), finished plans summarised here, measured tables moved to `docs/results/`; BUGS.md given IDs, an index and area sections.
- All code moved into one `optionpricing/` package (`git mv`, CamelCase modules renamed), generated outputs to `artifacts/`, personal notes to `notes/`, `AUDIT.md` deleted, `pyproject.toml` added; README revised.
- Review rule: review-agent reuses the dispatcher's reported test runs instead of rerunning them.
- ruff configured and run once over the repo; hooks in `.claude/settings.json`: ruff + matching unit test after edits, a commit gate (message format, ruff, unit suite, mutation check when its inputs change), the roadmap at session start, a living-docs reminder at stop.

**Outcome:** 771 tests (674 unit + 97 integration) pass after the move and the formatting, as before; 14/14 mutants killed; each phase approved by review-agent. Moving `course/` into `notes/` was left to the user (it was the session's working directory).
**Links:** `9a218a1`, `5b7b041`, `3b004a8`, `e5a190a`, `30c8442`, `5a353d9`, `611da60`, `865933c`, plus the hooks commit; [B-033](BUGS.md#b-033-smoke-tests-looked-for-checkpoints-outside-artifacts-after-the-package-move), [B-034](BUGS.md#b-034-formatting-the-code-broke-two-mutants-source-patterns).

## Rewrite REMINDER.md into up-to-date chapters (2026-10-28, done)
- REMINDER.md (gitignored notes) had grown as a log: commit-dated headers, "as built (step N)" sections, a duplicated summary, stale statements and no foundations.
- Restructured with the user into numbered chapters that each explain the current code: Part I foundations (GBM, Black-Scholes, LSM, the hedging env, SAC), Part II the surrogate, Part III hedging, and a legacy appendix ("is the MLP useful?").
- Measured evidence kept, process notes dropped (they are in BUGS.md); a backup of the old file is outside the repo.

**Outcome:** done, except chapter 11 (ablations), which moved to the active "Surrogate ablations and final model" workstream.
**Links:** `0325254`, `a3cd013` (code comments no longer cite REMINDER.md).

## Restructure: ML/ for everything learned, Hedging/ for the hedging problem (2026-10-22, done)
- ML code was spread over `AmericanOptionPricing/`, a top-level `datasets/` (shadowing the HuggingFace package) and `AmericanHedging/`.
- Chosen layout (option B of three): `ML/` for what is learned, `Hedging/` for the learner-independent finance problem; pricing folders unchanged. Moved with `git mv`, `Hedge.py` split, imports and string references rewritten.

**Outcome:** 427 unit and 91 integration tests passing after the move, as before.
**Links:** `21a2360`.

## Faster dataset generation (2026-10-22, done)
- A profile showed `LongstaffSchwartz.fit` at ~90% of a sample's time, mostly unused Greeks, SVD `lstsq` on 10k x 4 systems and scipy's generic normal cdf/pdf.
- Added a `compute_greeks` flag, normal-equations least squares in price-only mode (the hedging path keeps `lstsq`: the normal equations cost ~1e-5 in the Laguerre deltas) and `ndtr` in Black-Scholes. Labels unchanged.

**Outcome:** the run restarted with `--nb_jobs 10`.
**Links:** `6afd736`.

## Resumable dataset generation (2026-10-20, done)
- Two generation runs were lost to a kill.
- Seeded the parameter draw and each sample's paths (`--seed`); finished chunks are saved and skipped on a re-run (`--chunk_size`). Later shared with the tree generator through `ML/surrogate/chunks.py`.

**Outcome:** an interrupted run resumes, losing at most one chunk.
**Links:** `29e3602`; [B-017](BUGS.md#b-017-dataset-generation-loses-all-work-when-interrupted).

## Modularize the test helpers (2026-10-02, done)
- Pulled duplicated helpers into shared modules: a fake LSM factory, a state builder, CLI args built from the real parsers, one subprocess helper (`tests/helpers.py`; no `conftest.py`, as no fixture is shared).
- Split `test_hedge.py` by concern (`tests/unit/test_hedge_*.py`, fakes in `tests/unit/hedge_fakes.py`).

**Outcome:** a layout or CLI change is edited in one place.
**Links:** `f8aef8e`, `d90b14e`.

## Test suite cleanup (2026-10-02, done)
- A whole-suite review (419 passed, 2 skipped) found it thin where silent failures cost most, ~15 duplicate tests, and tests that would pass with broken code.
- Fixed `HedgingEnv` for options exercised at row 0, tested the SAC update math, tightened weak tests, added missing coverage, removed duplicates.

**Outcome:** a stricter suite; the bugs it surfaced are in BUGS.md.
**Links:** `04aa20f`, `91691cb`, `cc607e9`, `d53ee9b`, `1be10fd`, `d90b14e`; [B-011](BUGS.md#b-011-hedgingenv-mishandles-options-exercised-at-row-0), [B-015](BUGS.md#b-015-longstaffschwartzcalculate_option_price-returns-0-before-predict_payoff), [B-014](BUGS.md#b-014-r2_fn-returns-nan-inf-for-constant-targets).

## ML surrogate: simple basis, calls and puts, regenerated LSM dataset (2026-10-02 -> 2026-10-20, superseded)
- Switched the LSM surrogate's labels to the simple basis, added `is_call` as a 5th input (one net for calls and puts, calls labelled with the control-variate LSM), mixed call/put generation, per-type `test-ml` errors, and stored the LSM settings in the dataset.
- The dataset regeneration, retrain and comparison were never run: the tree-teacher overhaul replaced the LSM surrogate, which is kept as `ML/surrogate/legacy/` without a CLI command.

**Outcome:** code done (APPROVE, 430/430 passing); the open steps were dropped with the switch to the tree teacher.
**Links:** `737dce8`, `8137fca`, `8411600`.

## Bring the README up to date (2026-10-02, done)
- Reran `price`, `test-ml` and pytest and refreshed their numbers; documented the control variate, the horizon fix, the simple-vs-Laguerre equivalence and the then-stale ML dataset; updated the usage table and the hedging architecture notes.

**Outcome:** README matched the code as of that date.
**Links:** `61d9222`, `e9cd156`.

## Learned no-trade band action mode (2026-10-01, done)
- `gap_fraction` can only hold still in the limit (tanh never reaches -1), so every "hold" still paid the fixed cost.
- Added `--action_mode band`: a 2-D action giving a state-dependent band half-width and a rebalancing target, so an exact hold covers a whole region of states and `delta_band` is a constant action. Vector actions in `train()` and `ReplayBuffer`.

**Outcome:** matches or beats the best fixed band at 1% and at 1% + $0.05 fixed.
**Links:** `59d2a5e`, `36dff7b`, `be73d51`; [B-010](BUGS.md#b-010-rl-policy-under-trading-costs-keeps-trading-every-day-a-simple-band-beats-it).

## Hedge under trading costs (2026-10-01, done)
- Exposed `--prop_tc`, added the `delta_band` baseline (`--band`, `--band_target {delta,edge}`) and measured it over a cost grid (`docs/results/hedging-costs.md`).
- Decided with the user: proportional 1%, `residual_scale` 0.25, fixed-cost mechanism deferred. RL at 1% beat daily delta but kept trading daily and lost to the band.
- Added `--action_mode gap_fraction` (fraction of the gap to delta closed per step): a big gain, plateauing ~0.006-0.009 behind the band by episode ~1750 of 3000. A `risk_lambda` sweep and Deep Hedging were left for later.

**Outcome:** RL closes most of the gap to the band under costs (APPROVE, 351/351 passing); the band action above closed the rest.
**Links:** `b5fb02f`, `2541bcb`, `6e590d4`; `docs/results/hedging-costs.md`; README "Hedging under trading costs".

## Checkpoint the hedging policy on a fixed validation set (2026-10-01, done)
- `train()` picked the checkpoint by the trailing-50 mean raw reward, which mostly measures which paths were drawn.
- Validation on held-out paths (own seed, default `seed + 1000`, own LSM fit, built before the training simulation since `GBM` reseeds `np.random`), scored in terminal mode with the batched `HedgingEnv.rollout_pnl`, criterion P&L std (or `cvar`); the untrained policy is scored first. `deterministic_hedge` is shared by validation and `test-hedge`.
- Found and fixed "CVaR" being the VaR in `evaluate()`.

**Outcome:** puts beat the LSM delta hedge by 20-25% in P&L std, calls match it (APPROVE, 293/293 passing).
**Links:** `064822b`, `6351d86`; [B-008](BUGS.md#b-008-rl-hedging-policy-trails-the-lsm-delta-hedge), [B-009](BUGS.md#b-009-95-cvar-in-hedging-evaluation-is-actually-the-95-var).

## Residual-on-delta hedging policy (2026-09-30, done)
- The plain RL policy tracked exact delta (corr 0.92-0.96) but sat 0.07-0.10 away from it, with ~2x the LSM delta hedge's P&L std.
- The policy now outputs a correction `hedge = clip(delta + c tanh(u), -1, 1)`; the critic sees the squashed residual; `c` (`residual_scale`, default 0.1) is a buffer saved in the checkpoint, old checkpoints load as 0.

**Outcome:** beats plain RL, still trailed LSM delta until validation checkpointing (APPROVE, 220/220 passing).
**Links:** `c4c34a6`.

## Fix LSM exercise decisions and Greeks (2026-09-30, done)
- Moneyness bins zeroed ITM delta and leaked look-ahead into exercise; the ITM-only fit extrapolated OTM Greeks; plain LSM's spurious call exercise was regression noise against a ~0.1 margin.
- Pathwise-delta regression for the Greeks (bins/ridge dropped), a European control variate in the continuation regression (calls only), the 364-day horizon fixed, reference-based tests; hedging policies retrained.

**Outcome:** LSM delta now matches the exact delta (APPROVE on each step, 196/196 passing).
**Links:** `4b04c0a`, `5b00207`, `f263fb5`, `0a9709f`, `c003285`; [B-006](BUGS.md#b-006-lsm-early-exercises-american-calls-and-mis-estimates-delta), [B-007](BUGS.md#b-007-simulated-horizon-was-one-step-short-of-the-maturity).

## Fix the hedging objective so SAC has a reason to hedge (2026-09-29, done)
- Earlier SAC tuning (alpha, lr, 10x training, a cleaner delta feature) all plateaued on `no_hedge`: under the risk-neutral drift every hedge has ~the same expected P&L, the per-step `risk_lambda` penalty pushed toward not hedging, `gamma = 0.99` discounted the terminal payoff to ~2.6%, and the entropy term drowned the per-step signal.
- Accounting-P&L reward mode in `HedgingEnv`, SAC discount exposed (default 1.0), reward scaling and automatic entropy tuning, new `train-hedge` defaults.
- The follow-ups (LSM fix, residual policy, validation checkpointing) are their own entries above; Deep Hedging is in the backlog.

**Outcome:** beats the LSM delta hedge on 4 seeds out of sample, calls and puts (APPROVE, 152/152 passing).
**Links:** `3b26361`, `7b7cab4`, `040af43`, `9ebd989`, `437e6bd`, `df92cb5`, `1991ac7`; [B-005](BUGS.md#b-005-rl-hedging-objective-gives-no-incentive-to-hedge).
