# Roadmap

What is being worked on and what comes next. Finished workstreams move to `.claude/PLAN_ARCHIVE.md`; measured results go to `docs/results/`, problems to `.claude/BUGS.md`.

**How to use this file**
- One `###` entry per workstream, under **Active** or **Backlog**, and one row in the table below. Before starting new work, add its entry here first.
- An entry has a **Goal** (the problem and the chosen approach, in a paragraph), then its steps. Each open step is `- [ ] Title` with an indented line or two on what it does and why. A finished step becomes `- [x] Title`, and its description is dropped.
- A **Backlog** entry has a **Done so far** summary instead of ticked steps, then the **Next** steps.
- When every step is done, replace the entry with a short summary in `.claude/PLAN_ARCHIVE.md` and remove its table row.
- Every workstream also follows CLAUDE.md's done bar (tests, a review, the living docs updated), so those steps are not repeated in each entry.

| Workstream | Status | Next step |
|---|---|---|
| [Dividend-paying stocks](#dividend-paying-stocks) | backlog | Explain the theory to the user |
| [Benchmark against fast American-put methods](#benchmark-against-fast-american-put-methods) | backlog | Explain the theory to the user |
| [Longstaff-Schwartz](#longstaff-schwartz) | backlog | Check the Laguerre basis against the paper |
| [Stochastic volatility](#stochastic-volatility) | backlog | Explain the theory to the user |
| [Hedging a bag of options](#hedging-a-bag-of-options) | backlog | Explain the theory to the user |

## Active

None. The next workstream comes from the backlog.

## Backlog

### Benchmark against fast American-put methods

**Goal:** find out whether the MLP surrogate is worth it against the classic fast pricers of American puts: analytic approximations (Barone-Adesi-Whaley, Ju-Zhong) and the integral-equation method of Andersen-Lake-Offengeim, compared on accuracy against the reference tree and on time per option, single and in batch.

**Done so far:** nothing. Kept for later: it needs theory the user does not have yet.

**Next:**
- [ ] Explain the theory to the user before writing any code
  The early-exercise boundary and the integral equation it satisfies, the quadratic approximation behind Barone-Adesi-Whaley and Ju-Zhong, and the fixed-point scheme of Andersen-Lake-Offengeim.
- [ ] Decide with the user which method to implement and how to compare it

### Longstaff-Schwartz

**Goal:** keep the LSM pricer faithful to Longstaff and Schwartz (2001) and collect its open questions in one place, so each one is checked against the paper before the pricer changes. The first one is the Laguerre basis. The paper weights each polynomial by `e^{-x/2}`, while `laguerre_poly_gen` does not, so the code's basis spans the same functions as `simple` (README, "The regression basis does not matter at degree 3").

**Done so far:** the pricer, its pathwise-delta Greeks and the European control variate for calls are built and tested (archived; [B-003](BUGS.md#b-003-lsm-deltagamma-estimates-unreliable-near-maturity) and [B-006](BUGS.md#b-006-lsm-early-exercises-american-calls-and-mis-estimates-delta)).

**Next:**
- [ ] Check the Laguerre basis against the paper
  Reread the paper and decide with the user whether the weight belongs in the code. If it does, compare the weighted basis with `simple` on price against the tree, exercise agreement and delta.

### Dividend-paying stocks

**Goal:** support a dividend yield `q`. Everything assumes a non-dividend stock, which is why an American call equals the European one and why the call halves of the hedging and ML work are closed-form. Dividends make the American call a genuine American option.

**Done so far:** nothing built. A design for the surrogate is sketched: instead of a second network for calls, use the put-call symmetry of American options under GBM (McDonald & Schroder 1998), `C(S, K, r, q, sigma, T) = P(K, S, q, r, sigma, T)`, i.e. per unit of strike `C / K = m * p(1 / m; rate = q, yield = r)`, so one put dataset and one put network price both.

**Next:**
- [ ] Explain the theory to the user before writing any code
  Continuous yield vs discrete cash dividends; the drift `r - q`; Black-Scholes-Merton and put-call parity with `q`; why dividends make early call exercise optimal (before ex-dates, or deep ITM when `q > r`) and how the put changes; the CRR probability with `r - q`; LSM's control variate stays valid but is no longer exact for calls; dividend income in the hedging P&L.
- [ ] Add `q` throughout
  `GBM`, Black-Scholes, the binomial trees, LSM, `option_value.py`, `HedgingEnv` (dividends on the hedge position) and the CLI. `q = 0` must reproduce current results exactly.
- [ ] Validate against the tree
  American call and put with `q > 0`: LSM price and exercise agreement vs CRR, deltas vs tree deltas; whether the call control variate still helps.
- [ ] Check the put-call symmetry on the tree
  American call vs put with `(S, K)` and `(r, q)` swapped, over the domain, to ~1e-12, before building on it.
- [ ] Surrogate over `(m, T, r, q, sigma)`
  A call query becomes a put at `1 / m` (`z -> -z`) with `r` and `q` swapped, so the domain needs identical `r` and `q` ranges and a symmetric `z` range (widen [-3.5, 3] to [-3.5, 3.5]; the `m` cap (0.4, 2.5) already is). Premium target on Black-Scholes-Merton.
- [ ] Price helper and evaluation for calls
  Map a call to the symmetric put and back (delta and gamma through the chain rule); `test-ml` scores calls against a call tree with `q`, per `|z|` bucket, plus `q = 0`, where the call must stay Black-Scholes.

### Hedging a bag of options

**Goal:** hedge several sold options on one stock together instead of one put per path. Their deltas partly offset, and one stock trade serves all of them, so costs should fall compared with hedging each one alone.

**Done so far:** nothing.

**Next:**
- [ ] Explain the theory to the user before writing any code
- [ ] Decide the design with the user
  Which options make up a bag, what the network reads about them, how early exercise of one put changes the book, and the baseline to beat.

### Stochastic volatility

**Goal:** move the project from constant volatility to the Heston model, where the variance `v_t` is its own random process, correlated with the stock. Under constant volatility the market is complete. The stock alone replicates the put, so at zero cost the delta hedge is optimal, and Deep Hedging can only win on costs and discrete trading. Under Heston a second Brownian motion drives the variance, and the stock cannot hedge it. The market is incomplete, the risk-minimizing hedge is no longer the delta, and the band network has something to learn even at zero cost (Buehler et al. 2019 make this point on Heston). Constant volatility stays as the special case `ξ = 0`, `v_0 = θ`, which must reproduce the current results. This workstream has three layers, and each is validated before the next one is built on it. They are reference pricers (European by Fourier inversion, American on a 2D finite-difference grid), a Heston put surrogate trained on that grid, and the Deep Hedging stack on Heston paths. The mean-reversion speed is written `κ_v`, because `κ` is already the fixed fee's smoothing width.

**Done so far:** nothing. The constant-volatility hedger is finished ([archive](PLAN_ARCHIVE.md#hedging-rebuild-2026-11-13---2026-12-29-done)), and its experiments leave stochastic volatility out.

**Next:**
- [ ] Explain the theory to the user before writing any code
  A full explanation with every derivation, in this order:
  - why constant σ fails: the implied-volatility smile, volatility clustering and the leverage effect;
  - the Heston SDEs, correlated Brownian motions, and the CIR variance with its mean reversion, positivity and Feller condition `2 κ_v θ ≥ ξ²`;
  - the pricing PDE, derived by hedging with the stock and a second option, the market price of volatility risk, and why the risk-neutral measure is no longer unique;
  - the characteristic function, from the affine ansatz and its Riccati ODEs, with the branch-cut fix of Albrecher et al. (2007), and the Fourier inversion that turns it into a price;
  - how `ρ` and `ξ` shape the smile;
  - the American put as a free boundary in `(S, v)`, and how a 2D grid solves it;
  - simulation schemes: full-truncation Euler and Andersen's QE (2008);
  - hedging in an incomplete market: the minimum-variance delta `∂V/∂S + (ρ ξ / S) ∂V/∂v`, and hedging volatility with a second instrument.
- [ ] Decide the design with the user
  The ranges of `κ_v`, `θ`, `ξ`, `ρ` and `v_0`, and whether the Feller condition is enforced. Whether the constant-volatility stack stays beside the Heston one or is replaced by it. The hedging instruments: the stock alone, or the stock plus a variance swap or a European put. What the hedger observes (`v_t`, or only prices). The market price of volatility risk (0, or a parameter).
- [ ] Heston path simulator
  A Heston class beside `GBM` in `optionpricing/core/`, with the QE scheme and full-truncation Euler as a check. Tests: the mean and variance of `v_T` against the CIR closed forms, Monte-Carlo European prices against the Fourier price, and `ξ = 0` matching `GBM`.
- [ ] European Heston pricer
  The semi-closed form by Fourier inversion of the characteristic function. It is the analytic part the surrogate's target subtracts, as Black-Scholes is now. Tests: Monte-Carlo prices, put-call parity, Black-Scholes as `ξ → 0`, and published reference values.
- [ ] American Heston reference pricer
  A 2D finite-difference solver in `(S, v)`, with an ADI scheme (Craig-Sneyd or Hundsdorfer-Verwer) and the early-exercise constraint by operator splitting (Ikonen-Toivanen). It plays the tree's role. One solve gives the price, delta, vega and exercise surface at every `(S, v, t)` for one `(T, r, κ_v, θ, ξ, ρ)`. Tests: its European version against the Fourier price, `ξ → 0` against the CRR tree, the benchmark of Clarke and Parrott (1999), and LSM with `v` as a second regressor.
- [ ] Heston surrogate dataset
  Inputs `(m, T, r, v, κ_v, θ, ξ, ρ)`, eight instead of four. The target is the early-exercise premium over the European Heston price, as for `PutSurrogate`, because it has no kink at the strike. Each grid solve gives many rows, as each tree does now. Sampling, sizes and grid resolution are set by checks, as in `generate_tree_dataset`.
- [ ] Heston surrogate training and evaluation
  The `tree_model.py` network with the new inputs, scored by `test-ml` against the grid per bucket. The hedger uses the vega as much as the delta, so both gradients are scored, not only the price.
- [ ] Exercise surface
  The holder exercises the first time `S_t ≤ S*(t, v_t)`, read from the grid. The boundary is now a surface, so the lookup interpolates in `v` as well as in time.
- [ ] Hedging dataset on Heston paths
  It also stores the variance paths, the Heston parameters of each contract and the surrogate vega.
- [ ] Policy and baselines
  The policy gains `√v_t`, the vega and the Heston parameters as inputs. Baselines: the Black-Scholes delta at `σ = √v_t` (a constant-volatility trader), the Heston delta `∂V/∂S` and the minimum-variance delta. With a second instrument, the policy outputs two positions and the P&L books both.
- [ ] Experiments
  Against the minimum-variance delta, over 4 seeds:
  - zero cost, where the network can beat the delta hedge without costs for the first time;
  - sweeps of `ρ` and `ξ`, to see the gain grow with the volatility risk;
  - `ξ = 0`, which must match the constant-volatility results;
  - costs, as in the constant-volatility experiments;
  - model risk: a policy trained on Heston paths and tested on GBM paths, and the reverse.
