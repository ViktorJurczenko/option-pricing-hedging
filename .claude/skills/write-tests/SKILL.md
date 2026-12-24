---
name: write-tests
description: Use when writing or expanding automated tests in this repo — new unit tests, integration tests, e2e/smoke tests, or a regression test for a bug that was just fixed. Applies whether invoked directly or dispatched to a subagent whose job is specifically to write tests. Trigger on "write tests", "add test coverage", "test this module", "add a regression test".
---

# Writing tests for this project

This skill covers writing tests. Reviewing them is part of the `review-changes` skill.

## A test must be able to fail

A test that passes on broken logic is worse than none, because it inflates confidence for free.

- Test through the public interface, not the implementation. A test that only restates the code is not useful.
- Ask of every test "what behaviour breaks if this is deleted?". If you can't name one, rewrite or drop it.
- No tautologies: asserting a constant you just set, only "no exception was raised" when there is a value to check, or a fake's own return value.
- Cover the boundaries, not just the happy path: empty input, zero and negative values, off-by-one edges, and violated preconditions raising their documented error.
- Try one small mutation of the code (flip a comparison, change a constant). If no test fails, that is a gap.

## Numeric code

- Prefer a relationship to a hardcoded number: a closed form, a finer tree, a finite difference. `test_basis_functions.py` checks derivatives against finite differences, and `tests/integration/test_pricing_convergence.py` checks Monte-Carlo and LSM against Black-Scholes and the tree.
- Invariants that hold over a range are worth a parametrized test: put-call parity, a call non-decreasing in `S0` and `sigma`, American price at least the European one, delta in `[-1, 0]` for puts and `[0, 1]` for calls.
- State in a comment where each tolerance comes from: a convergence rate, a bound, or a benchmark run. "What made it pass" is not a tolerance.
- Seed everything random (`torch.manual_seed`, `torch.Generator().manual_seed(seed)`, `np.random.default_rng(seed)`, `GBM(..., seed=...)`). A test that fails only sometimes has a missing seed: fix that, don't retry or loosen.
- If a tolerance has to be loose to pass reliably, raise the path or sample count instead, unless the test is a declared smoke test.

## Where tests go

- `tests/unit/test_<module>.py` for each source module. The post-edit hook finds tests by this name. The legacy hedging stack uses `tests/unit/hedging_legacy/`.
- `tests/unit/` is fast and isolated. `tests/integration/` runs several real components together and may be slower.
- The CLI is what users run, so wiring is tested through `run_cli` (`tests/integration/test_cli_smoke.py`), failure paths included: a non-zero exit with a message that names the fix.
- Name the behaviour, not the method: `test_calculate_option_price_raises_before_predict_payoff`.
- Reuse `tests/helpers.py` and `tests/unit/hedging_legacy/hedge_fakes.py`. There is no `conftest.py`: add one only when 3 or more files would share a fixture.
- No test touches the network. If code ever does, fake it at the boundary it calls, the failure path included.

## Regression tests

Every fixed bug gets a test that fails without the fix, in the test file of the module that had the bug. Name the wrong behaviour, and give one comment line with the BUGS.md ID and why it broke.

## Mutation check

`python -m tests.mutation.tree_evaluation_mutants` plants small bugs in `tree_evaluation.py` and expects each to fail its tests. It finds them by exact source text, so update it when that module changes. For another dense module (LSM regression, P&L arithmetic), mutate by hand and restore. Coverage and mutation tools are not installed: don't add one without asking.
