# The Deep Hedging model

This page explains the Deep Hedging model built in this project: what it does, how it is built, and the choices I made along the way, each with its motivation. The measured results, from the checks that pin each part to the evaluations of the hedgers, are on their own page, [hedging-results.md](hedging-results.md).

**What it does.** The model hedges a short American put. The hedger sells the put at the price given by the project's neural surrogate (`PutSurrogate`), then trades the stock once a day until the holder exercises or the put expires. A neural network chooses the stock position on each day. It does not output the position directly. It outputs a no-trade band around the surrogate's delta (Imaki et al. 2021), so it starts as the delta hedge and learns when a trade is not worth its cost. The aim is a hedge that stays safe when trading costs money, where rebalancing to delta every day spends most of the premium.

**How it learns.** The network is trained by Deep Hedging (Buehler, Gonon, Teichmann and Wood, 2019). Thousands of price paths are simulated, and one differentiable function books the hedge's final profit and loss (P&L) on each. Gradient descent then lowers a risk measure of those P&Ls, by default the conditional value at risk (CVaR) at 95%, the mean loss on the worst 5% of paths. The P&L is a known formula of the positions, so its gradient is exact, and the network is trained on the very number it is judged by.

**How it is built.** The pipeline has three steps, each run by its own command. `python -m optionpricing.ml.hedging.generate_hedge_dataset` simulates a bank of scenarios: paths, contracts, premiums, the surrogate's Greeks and the day each holder exercises. `python main.py train-hedge` trains the network on one bank and keeps its best epoch on another. `python main.py test-hedge` scores it on a third bank, next to analytic baselines (no hedge, delta, a fixed band and the Whalley-Wilmott band).

**Where it comes from.** The project's first hedger was a reinforcement-learning agent, Soft Actor-Critic (SAC). Its environment booked each hedge one day late ([B-037](../../.claude/BUGS.md#b-037-hedgingenv-applies-each-hedge-one-step-late)) and had no cash account ([B-038](../../.claude/BUGS.md#b-038-hedging-pl-has-no-cash-account-so-the-delta-baseline-hedges-the-wrong-liability)). Its exercise dates came from a rule fitted on the same paths it was tested on. Rather than patch it, I rebuilt the hedger on a correct P&L. SAC is kept as `train-hedge-legacy` and `test-hedge-legacy` for one later comparison.

**Status.** Everything on this page is built and runs through the commands above. The network is trained and scored on the full banks, and [hedging-results.md](hedging-results.md) holds the results. The fixed-fee sweep, a retrain with a faster CVaR threshold and a redesign for the fee ([The redesign under a fixed fee](#the-redesign-under-a-fixed-fee)) have run. Training under a fee was not stable ([B-045](../../.claude/BUGS.md#b-045-fee-trained-hedging-networks-collapse-once-the-cvar-threshold-reaches-its-level)). The training step has been rebuilt for it, and one seed of confirmation runs trains 40 epochs under the fee without a collapse ([Stable training under a fee](#stable-training-under-a-fee-draft)). The redesign's target output stays near its starting value without the gate. The work is planned in [`.claude/PLAN.md`, Hedging rebuild](../../.claude/PLAN.md#hedging-rebuild).

**Units.** Positions are in shares per option. Prices and P&L are per option at $K$ = 100, in dollars. Costs use a proportional rate $\varepsilon$ (1% means 1 cent per dollar traded) and a fixed fee $f$ per trade.

Each section below gives one choice: what was chosen, what it implies, and why.

## Contents

| Section | In short |
|---|---|
| [Deep Hedging instead of SAC](#deep-hedging-instead-of-sac) | The network is trained on the exact gradient of the risk it is judged by, with no critic and no reward shaping. |
| [One P&L function](#one-pl-function) | One discounted, differentiable function books every hedge, for training, testing and every baseline. |
| [The band network](#the-band-network) | The output is a no-trade band around delta. It holds still exactly and starts as the delta hedge. |
| [The inputs](#the-inputs) | Seven features of the path and the position, plus an optional distance to the exercise boundary. |
| [The exercise boundary](#the-exercise-boundary) | The holder exercises at the tree's boundary, one tree per contract, checked once a day. Its errors cost far less than the P&L's noise. |
| [The fixed fee: straight-through](#the-fixed-fee-straight-through) | The P&L charges the exact fee, and the gradient uses a smooth look-alike. |
| [The redesign under a fixed fee](#the-redesign-under-a-fixed-fee) | A learned target past the edge, decaying rates and clipping. In round 3 every fee run still collapses and the target is not learned, though a larger one would score about $0.5 better. |
| [The gate on the trade decision (draft)](#the-gate-on-the-trade-decision-draft) | Why the gradient misses fees saved later, checked by finite differences, and the straight-through gate that fixes it. Draft. |
| [Stable training under a fee (draft)](#stable-training-under-a-fee-draft) | Why fee training froze and collapsed, five mechanisms from a step-level probe, and the rebuilt training step: the batch's quantile as $w$, a start at the best constant band, a gate that cannot compound, a spike guard and full batches. Draft. |
| [Round 4: the network leads at every cost (draft)](#round-4-the-network-leads-at-every-cost-draft) | 4 seeds at 3 gate widths under 3 costs. The network has the best tail at every cost and loses no bucket, but pays more at 1%, and under the fee $\rho$ grows only at $\eta$ = 0.03 and 0.3, not at the best width. Draft. |
| [Round 5: the start of $\rho$, the gate and longer training (draft)](#round-5-the-start-of-rho-the-gate-and-longer-training-draft) | Under the fee $\rho$ leaves its start and the tail is flat in it, the gate beats no gate on 4 seeds, and 75 epochs gain nothing over 50. Draft. |
| [Round 6: the gate's width against the CVaR level (draft)](#round-6-the-gates-width-against-the-cvar-level-draft) | A lower CVaR level does not buy $\eta$ = 0.1 the mean of $\eta$ = 0.3. $\eta$ = 0.3 trained at 95% becomes the default, and the gate and the target are always on. Draft. |
| [The building blocks](#the-building-blocks) | Risk measures, costs and settlement each live in one file, shared by training and testing. CVaR at 95% is the default. |
| [The pipeline](#the-pipeline) | Dataset, training and testing are three steps, so one bank serves many experiments. |
| [How the pieces fit](#how-the-pieces-fit) | The types and functions of the pipeline, as a diagram. |
| [The defaults](#the-defaults) | A narrow contract family, daily rebalancing, cash settlement. The other settings are set by checks. |
| [Results, on their own page](hedging-results.md) | The checks that pin each part, and the evaluations of the hedgers. |

## Deep Hedging instead of SAC

The hedger is a neural network trained by Deep Hedging. A risk measure of the terminal P&L, computed over a batch of simulated paths, is minimized directly by gradient descent.

SAC learns differently. It treats the P&L as a black box and estimates its gradient with a second network, the critic, and with random exploration. It also optimizes a daily reward $x - \lambda x^2$, which only matches the variance of the final P&L when each daily reward has zero mean, and without a cash account it doesn't. Here the P&L is a known formula. Backpropagation through the whole path gives its exact gradient, so there is no critic, no exploration and no reward shaping, and the objective is the metric the hedger is judged on.

Two things follow. No labels are needed, since training lowers a score of the batch rather than an error against a target. And that score is a property of the whole batch. CVaR is the average of the worst 5% of paths, so a batch must be large for its tail to hold enough paths, about 4096 of them.

## One P&L function

One differentiable torch function books the P&L in today's dollars:

$$
\large \mathrm{PL} = p_0 + \sum_k \delta_k \big(\tilde S_{k+1} - \tilde S_k\big) - \sum_k \tilde c_k - \tilde Z
$$

Here $p_0$ is the premium received at $t_0$. $\tilde S_k = e^{-r t_k} S_k$ is the discounted share price, which is how cash earns the rate $r$. The position $\delta_k$ is chosen at $t_k$ and earns over $[t_k, t_{k+1}]$. $\tilde c_k$ is the discounted cost of the trade at $t_k$, the opening trade included. $\tilde Z$ is the discounted settlement at exercise or expiry: the payoff owed to the holder plus the cost of closing the share position.

The function takes any policy with one interface, inputs in and a position out. The network, every baseline, training and testing all call it, through `hedge_batch` and `hedge_bank` ([How the pieces fit](#how-the-pieces-fit)).

**Why one function.** The SAC environment got two terms wrong. It paid the gain over $[t_k, t_{k+1}]$ to the position chosen at $t_{k-1}$ ([B-037](../../.claude/BUGS.md#b-037-hedgingenv-applies-each-hedge-one-step-late)), and it had no premium and no cash account ([B-038](../../.claude/BUGS.md#b-038-hedging-pl-has-no-cash-account-so-the-delta-baseline-hedges-the-wrong-liability)). The lag survived because the accounting existed twice, in `HedgingEnv.step` and in `rollout_pnl`, and the copy kept the bug. With one function, a baseline and the network cannot be booked differently.

## The band network

The network outputs two numbers per day, $a_k$ and $b_k$. They become a band around the surrogate delta $\Delta_k$, and the position is yesterday's, moved just enough to stay inside it:

$$
\large l_k = -\mathrm{softplus}(a_k) \le 0, \qquad u_k = \mathrm{softplus}(b_k) \ge 0
$$

$$
\large \delta_k = \mathrm{clamp}\big(\delta_{k-1},\space \Delta_k + l_k,\space \Delta_k + u_k\big)
$$

This is the no-transaction band network of Imaki et al. (2021). I chose it for three properties.
- **It holds still exactly.** Inside the band the position is exactly yesterday's, so no cost is paid. Not being able to hold still was the SAC policy's main failure under costs ([B-010](../../.claude/BUGS.md#b-010-rl-policy-under-trading-costs-keeps-trading-every-day-a-simple-band-beats-it)).
- **It starts as the delta hedge.** With $a$ and $b$ started very negative, the band is tiny and the clamp returns $\Delta_k$ to within it. Training starts from a good strategy.
- **The band can change shape.** It can be wide where gamma is small, narrow near the strike close to expiry, and asymmetric if that helps. A fixed band can't.

**How it starts.** The output layer starts with zero weights and a bias of `init_logit` = −5 on both outputs. So the untrained band has the same half-width everywhere, $\mathrm{softplus}(-5)$ = 0.0067 shares, which is the delta hedge to within a few thousandths of a share. The network standardizes its features with the training bank's mean and standard deviation, and stores them, so a saved network reads raw features on any bank. The untrained network is scored on validation as epoch 0, and training returns the best epoch. So it never returns a network that hedges worse than delta on validation (`optionpricing/ml/hedging/hedge_training.py`).

## The inputs

On day $k$ the network sees seven features: $\ln(S_k/K)$, the time left $T - t_k$, $\sigma$, $r$, the surrogate's $\Delta_k$ and $\Gamma_k$, and its own previous position $\delta_{k-1}$.

All of them except $\delta_{k-1}$ depend only on the path, so they are computed once, when the dataset is generated. $\delta_{k-1}$ is needed because under costs the best trade depends on the position already held.

**Why no boundary input.** An 8th input, the distance to the exercise boundary $\ln\big(S_k / S^{\ast}(T - t_k)\big)$, was an option. With an optimal holder and a late one, it moved the CVaR by at most a cent ([hedging-results.md, The boundary input adds at most a cent](hedging-results.md#the-boundary-input-adds-at-most-a-cent)). Per unit of strike, the boundary is a function of $T - t_k$, $r$ and $\sigma$, so the distance is a function of inputs the network already has. The option was removed. It could come back under stochastic volatility, where the boundary also depends on the variance.

## The exercise boundary

The holder exercises the first time $S_t \le S^{\ast}(t)$, with the boundary $S^{\ast}$ read from the binomial tree (`exercise_boundary` in `optionpricing/pricing/american/batch_binomial_tree.py`). The holder checks once a day, day 0 included. A put not exercised early ends at expiry, and settlement pays it only if it is in the money.

How the exercise date $\tau$ is found stays a choice per dataset, so suboptimal holders can be tested too:

| Method | The holder exercises |
|---|---|
| `tree` | at the tree's boundary, optimally |
| `lsm` | by Longstaff-Schwartz's rule, fitted on the contract's own paths. It needs many paths per contract: with one, the fit is exact and the holder exercises with perfect hindsight |
| `never` | never early, so the put is European |
| `late` | at $(1 - \text{shift})\thinspace  S^{\ast}$, a fraction `shift` below the boundary |

One tree per contract gives $S^{\ast}$ at its levels, and the value on day $k$ is read off by linear interpolation in time (`daily_boundary` in `optionpricing/hedging/exercise.py`). Levels are `days / nb_steps` apart, so at 1000 steps the nearest one is at most 0.18 day from a daily date, for contracts up to a year.

**What the boundary is.** A put pays $K - S$, so exercising it is only worth considering when the stock is low. At every date there is a price $S^{\ast}(t)$ below which exercising now beats waiting. It is a price, in dollars, not a time. It rises toward $K$ as expiry nears, because waiting is worth less and less. For the default contract ($T$ = 1 year, $r$ = 5%, $\sigma$ = 20%), from a 16,000-step tree:

| Time left | 1 year | 3 months | 1 week | 0 (expiry) |
|---|---|---|---|---|
| $S^{\ast}$ ($) | 80.94 | 86.84 | 94.57 | 100 |

The exercise date $\tau$ of a path is the first day its price is at or below that day's $S^{\ast}$.

**How the tree finds it.** At each time step the tree lists the prices the stock can reach, from lowest to highest. At each of these nodes it compares two values:
- exercise: the payoff $K - S$;
- hold: the discounted average of the option's values one step later.

For a put, exercising wins at the low prices and holding wins at the high ones. So at each step the nodes split into two groups, exercise below and hold above, and the boundary lies between the highest node of the first group and the lowest node of the second. The nodes are 1.3% apart at 1000 steps. So the code places $S^{\ast}$ where "hold minus exercise" crosses zero, on a straight line between those two nodes. Today's step for the default contract:

| Node price ($) | Hold ($) | Exercise ($) | Hold − exercise ($) |
|---|---|---|---|
| 80.651 | 19.3440 | 19.3487 | −0.0047 |
| 81.678 | 18.3334 | 18.3220 | +0.0114 |

The zero crossing is at $80.95. Deep in the exercise region, hold minus exercise is about −$0.005. Waiting one step there only delays receiving $K$, which loses one step of interest, $K r \Delta t$ = 100 × 5% × 0.001 year.

**Why one tree per contract is enough.** The decision at a node depends only on its price, the time left, $r$ and $\sigma$, not on where the tree started. So $S^{\ast}/K$ depends only on the time left, $r$ and $\sigma$. One tree per contract then gives the boundary at every one of its steps, for any $S_0$, for about the cost of one price.

**Starting the tree at the strike, with extra nodes below.** To price an option the tree starts at today's price $S_0$. For the boundary the starting price does not matter, so the tree starts at $K$, and the function needs no $S_0$. A tree fans out from where it starts. After $i$ steps its $i + 1$ prices go from $K u^{-i}$ to $K u^{i}$, with $u$ = 1.0063 for the default contract at 1000 steps. Near the start the fan is narrow, about ±6% after 10 steps. The boundary is 19% below $K$, so for the first 33 steps no node is low enough to be exercised, and there is no boundary to read.

The fix widens the fan downward. At every step the tree also computes a few more prices below its lowest one, as if it had also started from $K u^{-2}$, $K u^{-4}$, and so on. This has three consequences:
- every step now has nodes on both sides of the boundary;
- the original nodes keep their values exactly, because a node's value comes only from the nodes it can reach later;
- each step costs one more node update per extra node, about $N \times$ `nb_extra_nodes` in total on top of the tree's $N^2/2$.

**How many extra nodes.** The count, `nb_extra_nodes` in the code (set by `_nb_extra_nodes`), must be large enough for the lowest starting price to sit below the boundary. The steps below use the default contract: $K$ = $100, $T$ = 1 year, $r$ = 5%, $\sigma$ = 20%, $N$ = 1000 steps.

**1. How the tree moves.** Each step lasts $\Delta t = T/N$ = 0.001 year. In one step the price is multiplied either by $u$ (up) or by $1/u$ (down), with $u = e^{\sigma \sqrt{\Delta t}}$ = $e^{0.006325}$ = 1.006345, so ±0.63% per step.

**2. Where the extra prices sit.** At one step, neighbouring prices differ by a factor $u^2$, since going from one to the next swaps a down move for an up move. The extra prices must stay on this grid, so that each leads to two prices of the next step by one up or one down move. So the starting step holds

$$
\large K u^{-2n}, \space \ldots, \space K u^{-4}, \space K u^{-2}, \space K
$$

and with $n$ extra nodes the lowest starting price is $K u^{-2n}$.

**3. The floor: the lowest the boundary ever goes.** The boundary itself is what is being computed, so it cannot set $n$. A lower bound on it can. An American put with more time left is worth at least as much as one with less, because it can follow any exercise plan the shorter one can, and has more besides. So at every price holding it is worth more, and exercising beats holding only at lower prices. The longer the maturity, the lower the boundary, and the put that never expires (the *perpetual* put) has the lowest boundary of all. That boundary has a closed form (Merton 1973):

$$
\large S^{\ast}_\infty = K \thinspace  \frac{2r}{2r + \sigma^2} = 100 \times \frac{0.10}{0.10 + 0.04} = 71.43
$$

Every finite-maturity boundary lies above it, $80.94 today for the default contract.

**4. The count.** $n$ is the smallest whole number with the lowest starting price at or below the floor. Write $b_\infty = 2r / (2r + \sigma^2)$ for the floor per unit of strike:

$$
\large K u^{-2n} \le K \thinspace  b_\infty \iff n \ge \frac{\ln(1/b_\infty)}{2 \ln u} = \frac{\ln(1/b_\infty)}{2 \sigma \sqrt{\Delta t}}
$$

For the default contract, $\ln(1/0.7143) / (2 \times 0.006325)$ = 0.3365 / 0.01265 = 26.6, so 27 extra nodes. The lowest starting price is then 100 × $u^{-54}$ = $71.07, below the $71.43 floor. Later steps reach lower still, since the fan keeps widening. The code:

```python
perpetual = 2 * r / (2 * r + sigma**2)
return int(np.ceil(np.max(np.log(1 / perpetual) / (2 * sigma * np.sqrt(dt)))))
```

When contracts are priced together they share one array, so `np.max` takes the largest count among them. With $r \le 0$ the count is 0, since there is no early exercise to find.

That is enough, because the tree's exercise threshold lies above the exact boundary, which lies above the floor. It was checked on contracts out to $T$ = 100 years. For the hedging family the count is at most 125 (at $T$ = 3 months, $\sigma$ = 30%, $r$ = 2%), so the extra work is up to about 25%. A thousand contracts drawn from the family take 3.6 s at 1000 steps.

**Accuracy.** The reference is the price where an 8000-step tree stops exercising today, found by bisection. Errors in dollars at $K$ = 100, for the default contract, read along one tree's curve as the hedger reads it:

| Time left | 1 year | 6 months | 3 months | 5 weeks | 1 week | 4 days |
|---|---|---|---|---|---|---|
| Nearest exercise node, 1000 steps | −0.31 | −0.21 | +0.16 | +0.19 | −0.14 | +0.41 |
| Interpolated, 1000 steps | −0.01 | +0.02 | +0.18 | +0.21 | +0.10 | +0.45 |
| Interpolated, 4000 steps | −0.08 | −0.03 | −0.02 | −0.01 | +0.05 | not measured |

- **The interpolation matters most early in the tree.** With a year left it cuts the error from 31 cents to 1.
- **Late in the tree the error grows.** The tree's threshold sits above the exact boundary, by an amount that shrinks with the step size. Late in a one-year tree the steps are those of the year, so the last 3 months get 250 steps instead of the 1000 a 3-month tree would use. Going to 4000 steps cuts the worst error over the first five times from $0.21 to $0.08.
- **The curve wiggles a little.** Neighbouring steps' nodes are offset by one up move, so the curve dips by up to a sixth of the node spacing (about $0.20) from one step to the next, mostly in the last few percent of the maturity.
- **The reference is itself uncertain** by about $0.03. With a year left, the 16,000-step value is 3 cents lower than the 8000-step one.

**On the daily grid, interpolating costs nothing.** Tree levels rarely fall on whole days, so `daily_boundary` interpolates between them. The alternative is a tree whose step count is a multiple of the contract's days, so that every day is a level. That needs one tree call per distinct maturity, since a call shares its step count. Both were compared with a day-aligned tree of about 8000 steps, on 200 contracts of the family (92 to 365 days, 148 distinct maturities, seed 0) with 50 paths each. Errors in dollars at $K$ = 100:

| Daily boundary | Max error ($) | Mean error ($) | Paths whose $\tau$ differs from the 8000-step tree's | Time (s) |
|---|---|---|---|---|
| Interpolated, 1000 steps | 0.61 | 0.064 | 395 of 10,000 | 1.7 |
| Day-aligned, about 1000 steps | 0.62 | 0.063 | 376 of 10,000 | 8.0 |

The two are equally accurate, because the error comes from the tree's step size and not from the interpolation. Aligning only makes the trees 5 times slower. Both maxima are with 1 day left, where the boundary rises steeply to the strike, the same growth late in the tree as in the table above. About 4% of paths change $\tau$ between 1000 and 8000 steps, so more steps is the lever if a check asks for more accuracy, not alignment.

**Why these errors are acceptable.** An error in $S^{\ast}$ matters through the exercise date it gives each path, and through what a wrong date costs. Both are small.
- **Most paths get the same exercise date.** The holder checks once a day. A path's date changes only if, on some day, its price falls between the tree's $S^{\ast}$ and the exact one, a band at most $0.45 wide. Most paths never land in it. A path that crosses the boundary in one move lands in it rarely, and is then exercised a day earlier or later. Only a path that drifts along just above the boundary for several days can move by more.
- **A wrong date costs almost nothing.** Inside that band, exercising and holding are worth almost the same. Just above the boundary the put is worth its payoff plus about $\tfrac{1}{2} \Gamma (S - S^{\ast})^2$ (smooth pasting). So a trigger off by $\eta$ dollars loses at most about $\tfrac{1}{2} \Gamma \eta^2$, however many days the date moves. Here $\Gamma$ is in shares per dollar. It is about 0.035-0.05 for most of the option's life (3.5-5 per unit of strike), so an error of $0.21 costs about <span>$</span>0.001. With 4 days left $\Gamma$ ≈ 0.17 (17 per unit of strike), and the error of $0.45 costs about $0.017.
- **That is far below the noise the experiments measure.** A correctly financed daily delta hedge already has a P&L standard deviation of $0.35 ([B-038](../../.claude/BUGS.md#b-038-hedging-pl-has-no-cash-account-so-the-delta-baseline-hedges-the-wrong-liability)). The worst boundary loss is 20 times smaller.
- **More accuracy is cheap if a check asks for it.** 4000 steps take 0.3 s per contract. The dataset step chooses the number of steps by such a check, like its other settings.

**Why not LSM.** The SAC environment fitted LSM's exercise rule on the same paths it then tested on, so its holder knew the test paths.

## The fixed fee: straight-through

### The problem

A trade of $x$ shares at price $S$ costs

$$
\large c(x, S) = \varepsilon \lvert x \rvert S + f \thinspace  \mathbb{1}[x \neq 0]
$$

`loss.backward()` needs the derivative of every step between the weights and the loss, $\partial c / \partial x$ included. The proportional part gives $\varepsilon S \mathrm{sign}(x)$, a real signal toward smaller trades. The fixed part gives nothing. The indicator $\mathbb{1}[x \neq 0]$ is flat everywhere except at 0, where its derivative is a Dirac delta. On a computer that is 0 for every path, and PyTorch treats the comparison `x != 0` as a constant anyway. The network would see the fee in the P&L but get no gradient from it, so it would learn as if the fee did not exist.

### The choice

The forward pass charges the exact fee. The backward pass uses the slope of a smooth look-alike, $s(x) = 1 - e^{-\lvert x \rvert / \kappa}$:

```python
hard = (x != 0).float()  # exact step: 0 or 1, no gradient
soft = 1 - torch.exp(-x.abs() / kappa)  # smooth look-alike, has a gradient
indicator = hard + (soft - soft.detach())
cost = eps * x.abs() * S + f * indicator
```

In the forward pass `soft - soft.detach()` is exactly 0, so `indicator` equals `hard` and the fee is exact. In the backward pass `hard` and `soft.detach()` count as constants, so the gradient comes from `soft` alone:

$$
\large \frac{d\thinspace \mathrm{indicator}}{dx} = s'(x) = \frac{\mathrm{sign}(x)}{\kappa} \thinspace  e^{-\lvert x \rvert / \kappa}
$$

### What the gradient says

With a fixed fee $f$ = 0.05 dollars and $\kappa$ = 0.01 shares:

| Trade $x$ (shares) | Fee charged in the P&L, forward (dollars) | Gradient of the fee, $f \thinspace  s'(x)$, backward (dollars per share) | What the gradient says |
|--:|--:|--:|---|
| 0.0005 (tiny) | 0.05 | 4.76 | "Shrink this trade, it costs a full fee for almost nothing." |
| 0.02 (small) | 0.05 | 0.68 | "Shrinking it helps a bit." |
| 0.2 (large) | 0.05 | ≈ 0 | "Shrinking it a little won't save the fee, so the fee is no reason to change." |
| 0 (holding) | 0 | 0 | Nothing to save. |

The table lists purchases ($x > 0$). A sale of the same size has the same gradient with a minus sign (−4.76, −0.68, ≈ 0), because the fee grows with $\lvert x \rvert$, so its slope follows $\mathrm{sign}(x)$. Gradient descent steps against the gradient, so both a purchase and a sale are pushed toward a smaller trade.

For scale, the proportional cost at $\varepsilon$ = 1% and $S$ = 100 has a gradient of 1 dollar per share. The fee pushes hardest on tiny trades, which are the ones a fixed fee makes wasteful.

### Why straight-through

| Option | P&L used in training | Gradient from the fee | Why not chosen |
|---|---|---|---|
| Ignore the fee in training | exact | none | the network learns as if the fee didn't exist |
| Smooth fee, annealed ($s(x)$ in the forward pass too, $\kappa$ shrunk over training) | undercharges small trades until $\kappa$ is small, since $s(x) < 1$ | slope of $s$ | trains on a P&L that is wrong early on |
| Score-function (REINFORCE) estimator | exact | unbiased but very noisy | brings back the random exploration Deep Hedging avoids |
| Exact boundary term (how the chance of crossing the band edge changes, times $f$) | exact | exact | involved to derive and code through a 365-day loop |
| **Straight-through** | **exact** | **slope of $s$** | chosen |

Straight-through is the only cheap option that keeps the P&L exact. Its approximation is confined to the direction of improvement.

### What it implies

The gradient is biased. It is the slope of $s$, not of the true expected fee. Its direction is right, since a smaller trade is closer to no trade, but its size depends on $\kappa$. A small $\kappa$ gives strong signals only for very small trades, and a large one pushes on bigger trades too. So $\kappa$ is a training setting, tried over a few values. Of 0.001 to 0.1 shares, 0.003 trains best ([hedging-results.md, Under a fixed fee the network only ties the best band](hedging-results.md#under-a-fixed-fee-the-network-only-ties-the-best-band)), so 0.003 is the default (`KAPPA`, `--kappa`). Those runs had no gate. With it, $\kappa$ shapes the closing trade's gradient only ([The gate](#the-gate)).

The fee widens the band through trading days only. On a day the network trades, the clamp puts $\delta_k$ on a band edge, and "shrink $x_k$" moves that edge toward yesterday's position, which widens the band. Once the trade is exactly 0, the fee and its gradient disappear. Holding days give no fee gradient, which is fine, because no fee was paid.

The reported numbers stay honest. The P&L, the loss value, validation checkpointing and testing all charge the exact fee. A poor $\kappa$ can make training less effective, but it can't make the results look better than they are.

## The redesign under a fixed fee

Under a fixed fee the round 2 networks had two weaknesses ([hedging-results.md, Under a fixed fee the network only ties the best band](hedging-results.md#under-a-fixed-fee-the-network-only-ties-the-best-band)). Their training collapsed once the CVaR threshold $w$ reached its level ([B-045](../../.claude/BUGS.md#b-045-fee-trained-hedging-networks-collapse-once-the-cvar-threshold-reaches-its-level)). And the clamp can only move a position to the band's edge, while the best analytic bands under a fee trade back to delta ([B-044](../../.claude/BUGS.md#b-044-fee-runs-scored-the-network-against-bands-that-trade-to-their-edge-only)). I added one change to the network and two to the training to address them.

| Change | What it does | Flag |
|---|---|---|
| Learned target | A third output $c_k$ moves a position that leaves the band past the edge $e_k$, a fraction $\rho_k = 0.9 \mathrm{sigmoid}(c_k)$ of the way to delta. $\rho$ starts at 0.006, so the untrained network trades to the edge. | `--learn_target` (always on since round 6) |
| Decaying rates | Each Adam rate falls by a cosine over the run, to the fraction given of its start. | `--lr_decay`, `--w_lr_decay` (removed since) |
| Clipping | The norm of the network's gradient is capped at every step. | `--grad_clip` (removed since) |

The two training changes were removed after round 3, replaced by the rebuilt training step of [Stable training under a fee](#stable-training-under-a-fee-draft).

$$
\large \delta_k = e_k + \rho_k \big(\Delta_k - e_k\big), \qquad e_k = \mathrm{clamp}\big(\delta_{k-1},\space \Delta_k + l_k,\space \Delta_k + u_k\big)
$$

**Why $\rho$ is capped at 0.9.** The decision to trade has no gradient, so the edges learn only through the point the position is moved to. That point moves by $1 - \rho$ times the edge's move. At $\rho$ = 1 the band's width would get no gradient at all.

### Round 3: neither change works yet

Round 3 tested the redesign under the round 2c fee setting, a <span>$</span>0.05 fee on top of the 1% cost at $\kappa$ = 0.003, and checked that it does not regress under proportional costs alone. Each arm has 4 seeds of 80 epochs. The schedule takes `lr` from 1e-2 to 1e-3 and `w_lr` from 1e-1 to 1e-2. The clipping cap is 5.67, three times the median of the per-epoch mean gradient norms of the first full-redesign run. The lead is the network's test CVaR minus Whalley-Wilmott's, with Whalley-Wilmott trading to delta under the fee and to its edge without it, the stronger target in each case. A positive lead means the network has the better tail.

| Arm | Test CVaR 95% ($) | Lead over Whalley-Wilmott, mean of seeds ($) | Lead, range over seeds ($) | Trades per path | Worst rise above the best validation loss after epoch 10 ($) |
|---|---|---|---|---|---|
| Fee: schedule and target | −6.110 | +0.22 | −0.05 to +0.63 | 22.1 | 6.4 to 16.8 |
| Fee: schedule only | −6.141 | +0.19 | +0.02 to +0.27 | 20.8 | 9.1 to 18.5 |
| **Fee: schedule, target and clipping** | **−5.948** | **+0.38** | −0.06 to +0.66 | 20.1 | **5.4 to 6.5** |
| Fee: target only, constant rates | −6.054 | +0.28 | +0.09 to +0.64 | 19.8 | 9.1 to 18.2 |
| Fee: round 2c, constant rates, no target | −6.163 | +0.17 | −0.05 to +0.62 | 22.6 | |
| 1% only: schedule and target | −3.655 | +0.96 | +0.96 to +0.96 | 57.7 | 0.12 to 0.26 |
| 0.1% only: schedule and target | −1.314 | +0.23 | +0.23 to +0.23 | 105.7 | 0.02 to 0.04 |

Under the fee, Whalley-Wilmott trading to delta scores −6.330 with 7.6 trades per path. Each seed's lead has a paired bootstrap SE of 0.05 to 0.06 under the fee and 0.01 to 0.03 without it. The round 2 proportional networks, rescored against bands that trade to delta, confirm that edge is the stronger target there. The bands score −4.729 to edge and −5.733 to delta for the fixed band at 1%, and −1.549 to edge and −1.664 to delta at 0.1%.

**Source.** `artifacts/runs/hedging/2026-12-02_round3/report/*.json`, the training histories in `artifacts/runs/hedging/2026-12-02_round3/hist/` and the status lines of `artifacts/runs/hedging/2026-12-02_round3/status.txt`. The SEs and the values of $\rho$ are in `artifacts/runs/hedging/2026-12-02_round3/analysis/bootstrap_rho.txt` (about 10 min), and the probe below in `artifacts/runs/hedging/2026-12-02_round3/analysis/rho_probe.txt` (about 5 min). Both scripts sit next to their outputs and run from the project root.

**What the table shows.**
- **Every fee run still collapses.** All 16 rise more than $0.5 above their best validation loss after epoch 10, so the stability goal fails. Most collapses come at epochs 18 to 34, a few epochs after $w$ reaches its level, as in round 2c. By then the cosine has only taken `lr` down to 0.0066-0.0095, so the schedule barely acts before the collapse. Two runs end frozen at the no-hedge level, with a zero gradient, as in [B-043](../../.claude/BUGS.md#b-043-fee-trained-hedging-networks-freeze-with-zero-gradient).
- **Clipping helps the network recover, not avoid the collapse.** Its worst rises are the smallest, two of its seeds find their best epoch after a first collapse (epochs 42 and 48), and its mean best validation loss is the lowest, 5.925 against 6.05 to 6.13 for the other fee arms.
- **The lead criterion passes on paper only.** Every fee arm's mean lead is above round 2c's +0.17, but the seeds of one arm spread over about $0.3, more than the gaps between arms. Only the clipping arm stands out, and 4 seeds cannot settle it.
- **Proportional costs do not regress.** Both costs match round 2 to within a cent, and the four seeds agree to $0.002.

**The target is not learned.** On the trades the fee networks make, $\rho$ has a median of at most 0.001 and never exceeds 0.017. Training pushed it below its starting 0.006. Yet a larger $\rho$ is clearly better. The probe below takes three trained fee networks, shifts the target's bias so every trade goes about $\rho$ of the way to delta, and scores the exact validation CVaR loss, with no retraining.

| Network | Validation CVaR loss as trained ($) | At $\rho$ ≈ 0.2 ($) | At $\rho$ ≈ 0.5 ($) | At $\rho$ ≈ 0.8 ($) | Trades per path, as trained and at 0.8 | Training-loss slope in the target's bias, by autograd |
|---|---|---|---|---|---|---|
| Fee, schedule and target, seed 1 | 5.735 | 5.658 | 5.518 | **5.193** | 19.8, 12.3 | +1.4 × 10⁻³ |
| Fee, with clipping, seed 4 | 5.654 | 5.563 | 5.436 | **5.217** | 18.7, 11.6 | −1.1 × 10⁻⁴ |
| Fee, target only, seed 2 | 5.698 | 5.613 | 5.508 | **5.280** | 15.2, 9.5 | −2.4 × 10⁻⁴ |
| 1% only, seed 1 | **3.623** | 3.667 | 3.799 | 4.148 | 58.9, 43.5 | +2.7 × 10⁻⁵ |

Under the fee, moving $\rho$ from its trained value to about 0.8 lowers the validation loss by $0.42 to <span>$</span>0.54, while the slope autograd reports in that direction is tiny or of the wrong sign. Under 1% alone a larger $\rho$ hurts, as the design expects.

**Why the gradient misses it.** Verified by the finite-difference check in [The gate on the trade decision](#the-gate-on-the-trade-decision-draft). A larger $\rho$ pays off by making later trades rarer, since the position starts further from the edges. Whether a later trade happens is a discrete event. The straight-through fee gives a gradient only through the size of a trade that does happen, and only for trades near $\kappa$ in size ([What it implies](#what-it-implies)). So the gradient sees the extra proportional cost of a larger trade today, but not the fees it saves later.

## The gate on the trade decision (draft)

> **Draft.** Information first, wording later: this section is rewritten with the rest of the hedging docs once the model is done ([`.claude/PLAN.md`, Hedging rebuild](../../.claude/PLAN.md#hedging-rebuild)).

### The check: autograd misses the fees saved later

`artifacts/runs/hedging/2026-12-02_round3/analysis/rho_gradcheck.py` (about 15 min, output in `artifacts/runs/hedging/2026-12-02_round3/analysis/rho_gradcheck.txt`) takes round 3 networks and compares three slopes of the training loss `cvar_loss(pnl, w)` in the target logit's bias, on the 10,000 validation paths with the network's trained `w`:
- autograd, with the straight-through fee as trained;
- autograd with the fee removed from the gradient (the fee still in the forward P&L);
- a central finite difference of the exact loss on the same paths and the same `w`, at steps $h$ = 0.05, 0.2 and 0.5 in the bias, with the fee and with the fee removed from the P&L ($f$ = 0).

Slopes in units of 10⁻³ per unit of bias. Negative means a larger $\rho$ lowers the loss. "Trained" is the trained bias ($\rho$ ≈ 0.005), "0.5" the bias that gives $\rho$ = 0.5 on every trade.

| Network, point | Autograd, straight-through fee | Autograd, fee not in the gradient | Finite difference with the fee, h = 0.05 / 0.2 / 0.5 | Finite difference, fee removed from the P&L |
|---|--:|--:|---|---|
| Fee, schedule and target, seed 1, trained | +1.35 | −3.64 | −3.7 / −4.4 / −5.5 | −0.01 to −0.06 |
| Fee, with clipping, seed 4, trained | −0.11 | −0.24 | −1.2 / −3.2 / −4.4 | −0.04 to −0.06 |
| Fee, target only, seed 2, trained | −0.24 | −0.42 | −2.4 / −4.1 / −4.9 | about −0.1 |
| Fee, schedule and target, seed 1, at 0.5 | −230 | −277 | −81 / −94 / −106 | −5 to −7 |
| Fee, with clipping, seed 4, at 0.5 | +7.2 | +2.5 | −136 / −104 / −93 | −0.9 to +7.7 |
| Fee, target only, seed 2, at 0.5 | −10.9 | −15.4 | −117 / −92 / −77 | −7 to −21 |
| 1% only, seed 1, trained | +0.027 | +0.027 | −0.007 / +0.064 / +0.053 | same as with |
| 1% only, seed 1, at 0.5 | +221 | +221 | +234 / +193 / +179 | same as with |

What it shows:
- **Under the fee the true slope is clearly negative, and it is all fee.** With the fee removed from the P&L, the finite difference at the trained point is about 0.
- **Autograd is wrong under the fee.** It is 5 to 20 times too small, of the wrong sign (seed 1 trained, seed 4 at 0.5), or, once, too large (seed 1 at 0.5). On seed 1 the straight-through fee term alone pushes the wrong way: without it autograd says −3.6, with it +1.35. It sees a larger $\rho$ as a larger trade today, and "shrink the trade" is all the fee's straight-through gradient can say.
- **Without the fee autograd matches the finite difference** (1% only, +221 against +179 to +234). The pathwise gradient is fine, and the hard trade decision is what breaks it under a fee.
- **The batch loss is smooth.** It varies smoothly with $\rho$, and the three step sizes agree to within a factor of about 1.5, so a finite-difference fallback for a scalar $\rho$ is viable.

This confirms the mechanism of [B-046](../../.claude/BUGS.md#b-046-the-fee-trained-network-never-learns-its-target-output).

### The gate

Backpropagation already goes through the whole path, so the chain from $\rho_k$ to a fee three dates later exists. It is cut at one place, the decision to trade. Write the signed distance outside the band

$$
\large d_k = \max\big(\Delta_k + l_k - \delta_{k-1},\space \delta_{k-1} - \Delta_k - u_k\big)
$$

positive outside the band, at most 0 inside. The decision is $g_k = \mathbb{1}[d_k > 0]$. The gate makes it straight-through, as the fee is: forward the exact step, backward the slope of $\mathrm{sigmoid}(d_k / \eta)$, with $\eta$ a width in shares. The position and the cost are written as those of "trade with probability $g_k$", to a target $\tau_k$ (the edge, then $\rho_k$ of the way to delta):

$$
\large \delta_k = \delta_{k-1} + g_k \big(\tau_k - \delta_{k-1}\big), \qquad c_k = g_k \big(\varepsilon \lvert \tau_k - \delta_{k-1} \rvert S_k + f\big)
$$

Forward both equal the hard rule's exactly, so the P&L and every reported number are unchanged. Backward, a fee three dates ahead reaches $\rho_k$:

$$
\large \frac{\partial c_{k+3}}{\partial \rho_k} = \big(\varepsilon \lvert \cdot \rvert S + f\big) \thinspace \frac{\mathrm{sigmoid}'(d_{k+3} / \eta)}{\eta} \thinspace \frac{\partial d_{k+3}}{\partial \delta_{k+2}} \frac{\partial \delta_{k+2}}{\partial \delta_{k+1}} \frac{\partial \delta_{k+1}}{\partial \delta_k} \frac{\partial \delta_k}{\partial \rho_k}
$$

On a held date $\partial \delta_{k+1} / \partial \delta_k$ = 1 exactly, since the gate's slope in the position reads the held position as a constant, so the signal crosses the held dates intact. With the full slope the factor was not 1, and it compounded over the dates ([Why the gate's gradient exploded](#why-the-gates-gradient-exploded)). The band's edges get the same signal, through $d$: a wider band means fewer crossings. The proportional cost goes through the gate too, so the gradient sees both costs a skipped trade saves, not only the fee. Under the gate the fee's gradient no longer uses $\kappa$ on trades. $\kappa$ still shapes the closing trade at settlement.

Pinned by `tests/unit/test_pnl.py::test_the_gate_lets_a_fee_three_dates_ahead_reach_the_choice_that_risks_it`. A flat path, a band whose centre drifts up, and a position held for three dates that sits 0.005 shares inside the edge on day 3. Without the gate the slope of the costs in $\rho_0$ is 0. With it, the slope matches the closed form $f \thinspace \mathrm{sigmoid}'(d_3/\eta)/\eta \cdot 0.1$, plus the small terms of the held days.

### Where it lives

| Piece | Where | What |
|---|---|---|
| `band_trade(position, lower, upper, target, gate_width)` | `optionpricing/hedging/trades.py` | The one rule by which a band holds or trades. Returns a `Trade(position, planned, indicator)`. The network and the band baselines (`band_hedge`, `whalley_wilmott`) all call it. |
| `hedge_pnl` | `optionpricing/hedging/pnl.py` | A policy may return a `Trade`. The cost is then `transaction_cost(planned, S, ..., indicator=indicator)` = `indicator * (ε |planned| S + f)`. A bare position keeps the old path (`no_hedge`, `delta_hedge`, the baselines). |
| `BandNetwork(..., init_rho, gate_width)` | `optionpricing/ml/hedging/hedge_model.py` | `init_rho` the starting $\rho$, default None (0.006, almost at the edge). `gate_width` = $\eta$, default `GATE_WIDTH` = 0.3, always positive: the network always returns a `Trade`. The width is a training setting and is not saved, so a loaded network has the default. The cap on $\rho$ is the constant `RHO_MAX` = 0.9. |
| `HedgeTrainConfig.gate_width`, `FEE_INIT_RHO` | `optionpricing/ml/hedging/hedge_config.py`, `optionpricing/ml/hedging/hedge_training.py` | $\eta$ is constant over the run. $\rho$ starts from the costs, with no setting: at `FEE_INIT_RHO` = 0.5 under a fixed fee, else at 0.006. |
| `--gate_width` | `python main.py train-hedge` | The same, as a flag. |

**Why $\rho$ can now start at 0.5.** Starting at 0.5 lets training move $\rho$ either way, so its direction checks the gradient: up under the fee, down under 1% alone.

**Why the cap stays at 0.9.** The cap was there because without a gate the edges learn only through the target, scaled by $1 - \rho$. With the gate they also learn through how often the band is crossed, so a cap of 1 became possible, and the cap was a setting (`--rho_max`) for a while. No run ever used another value, so it went back to a constant. Rounds 4 and 5 stored the cap at 0.9, and their networks were saved again without it.

**$\eta$ is a bias-variance knob,** like $\kappa$. A small $\eta$ gives a gradient only to positions very near an edge, a large one to positions far inside too. It is chosen by a check: round 4 tries 3 values, and round 6 fixes 0.3 ([Round 6](#round-6-the-gates-width-against-the-cvar-level-draft)).

### Short check: does $\rho$ move the right way

`artifacts/runs/hedging/2026-12-14_gate-check/gate_check.py` (about 10 min, output in `artifacts/runs/hedging/2026-12-14_gate-check/gate_check.txt`, histories in `artifacts/runs/hedging/2026-12-14_gate-check/*.json`). Seed 1, 10 epochs on the round 3 banks, round 3's schedule (`lr` 1e-2 to 1e-3, `w_lr` 1e-1 to 1e-2), `--learn_target --init_rho 0.5`, $\eta$ = 0.01 where gated. Fee is 1% plus <span>$</span>0.05 at $\kappa$ = 0.003. $\rho$ is measured on the validation trades of the best network.

| Run | Validation CVaR loss, untrained ($) | Best ($), epoch | $\rho$ on trades, mean | Trades per path |
|---|--:|---|--:|--:|
| Fee, with the gate | 22.67 | 13.55, epoch 1, then frozen at 15.27 | 0.21 | 19.5 |
| Fee, no gate | 22.67 | 8.28, epoch 10, still falling | 0.06 | 34.0 |
| 1% only, with the gate | 9.53 | 3.84, epoch 10 | 0.07 | 41.0 |

- 1% only: $\rho$ falls from 0.5 to 0.07, as it should.
- Fee without the gate: $\rho$ falls to 0.06. The old fee gradient pushes $\rho$ down, as the check above predicts.
- Fee with the gate: from epoch 2 on the run sits at 15.27, the no-hedge level, the zero-gradient freeze of [B-043](../../.claude/BUGS.md#b-043-fee-trained-hedging-networks-freeze-with-zero-gradient). So it says nothing yet about $\rho$. Explained since: a stale $w$ emptied the tail, and the gate's gradient compounded over held dates ([Stable training under a fee](#stable-training-under-a-fee-draft)).

## Stable training under a fee (draft)

> **Draft.** Information first, wording later: this section is rewritten with the rest of the hedging docs once the model is done ([`.claude/PLAN.md`, Hedging rebuild](../../.claude/PLAN.md#hedging-rebuild)).

Under a fixed fee, training kept going wrong in two ways. Some runs froze: the gradient went to exactly 0, or the weights stopped moving, and the run never recovered. The others collapsed: a few epochs after their best, the validation loss jumped and the network started trading heavily. This section explains what caused both and how the training step was rebuilt so that neither can happen. It assumes only the CVaR objective of [The risk measures](#the-risk-measures) and the gate of [The gate on the trade decision](#the-gate-on-the-trade-decision-draft).

### What froze, and why

Round 3's collapses took 20 to 30 epochs to appear, and its logs had one line per epoch, too coarse to see a mechanism. So I wrote a short probe that logs every training step: the loss, the CVaR threshold $w$, how many paths are above $w$, how many of them never hold a share, the gradient norm and the trades per path. Each variant changes one thing.

**Probe setting.** The round 1 banks (`artifacts/runs/hedging/2026-11-18_round1/data/tree`, 50,000 training paths, 10,000 validation paths), a <span>$</span>0.05 fee on top of the 1% cost at $\kappa$ = 0.003, `--learn_target` with $\rho$ starting at 0.5, the 4 × 32 network, batches of 4,096, seed 1. `lr` falls by a cosine from 1e-2 to 1e-3 over 10 or 80 epochs, as in round 3, and a learned $w$ has its round 3 rate, 1e-1. Variants named `quantile_w` instead set $w$ to the batch's 95% loss quantile at every step.

It found five mechanisms. Each ends in a state that gradient descent cannot leave by itself.

| | Mechanism | What the probe showed |
|---|---|---|
| R1 | **A stale $w$ empties the tail** ([B-043](../../.claude/BUGS.md#b-043)). Under the fee the untrained delta hedge pays about <span>$</span>11 of costs, so the loss falls from about 22 to 6 within one epoch. A learned $w$ moves by about its learning rate per step and cannot follow. Once every loss is below $w$, the CVaR gradient is exactly 0. Adam's momentum still moves the weights for about 10 steps with no feedback, and the band widens into no hedge. Then the tail paths hold 0 shares on every date, so their P&L no longer depends on the network, and the gradient stays 0 for good. | With a learned $w$, from epoch 1 step 9 on no path is above $w$. Trades per path still fall from 80 to 26 to 12, and the run ends at the no-hedge level, 15.276. With `quantile_w`, 205 of 4,096 paths are in the tail at every step and none of them is unhedged. Validation is 9.35 after epoch 1 and 6.17 after epoch 2. |
| R2 | **The start is 30 times too narrow.** The untrained network is the delta hedge to within 0.0067 shares, which trades 138 times per path. The best constant band under the fee trades to delta and is 0.2 shares wide, with 4.8 trades per path ([`hedging-results.md`, Under a fixed fee the network only ties the best band](hedging-results.md#under-a-fixed-fee-the-network-only-ties-the-best-band)). The best band that trades to its edge is 0.1 shares, the start the tuning picks (see the fixes below). Getting from one to the other is a violent phase, and R1 strikes in it. | From the delta start with `quantile_w`: gradient norms of 10 to 33, and a bumpy validation loss (6.17, then 6.86). Started at the 0.2-share band without the gate: gradient norm about 1, and 5.34 after one epoch, below round 3's best networks (5.70 to 6.36). |
| R3 | **The gate's gradient compounds over held dates** ([B-048](../../.claude/BUGS.md#b-048)). Explained below. | At $\eta$ = 0.01, started at the 0.2-share band: gradient norms of 1e7 to 1e17 or infinite at every step, and a validation loss stuck at 6.457 to 6.460. The same start without the target: norm about 3. Without the gate: about 1. |
| R4 | **The last batch is small** ([B-049](../../.claude/BUGS.md#b-049)). 50,000 paths in batches of 4,096 leave 848, with 43 in the tail. | With `quantile_w`, the last step's norm is 33, 183 and 355 in the first three epochs, against about 10 for the full steps. |
| R5 | **One gradient spike makes a collapse** ([B-045](../../.claude/BUGS.md#b-045)). A step's gradient is thousands of times the usual size. Adam turns it into a jump of many learning rates, and the network lands in heavy trading. | 8 epochs from the 0.2-share band with `quantile_w`. With the gate at $\eta$ = 0.1, norms of 2 to 50, then 9,650 at epoch 4 step 8. The validation loss goes 5.14, 5.33, 6.70, then 16.93, and the mean costs from <span>$</span>1.9 to <span>$</span>4.9. Without the gate, no spike: 5.33, 5.21, 5.11, **5.02**, 5.11, 5.03, 5.16, 5.09. Round 3's collapses had spikes of up to 1e16. |

**Source.** `artifacts/runs/hedging/2026-12-14_freeze-probe/freeze_probe.py` (about 1 min per variant and epoch, from the project root: `python artifacts/runs/hedging/2026-12-14_freeze-probe/freeze_probe.py <variants> <epochs> <schedule epochs>`), with its outputs `artifacts/runs/hedging/2026-12-14_freeze-probe/probe1.txt` (R1 to R4, 3 epochs) and `artifacts/runs/hedging/2026-12-14_freeze-probe/probe2.txt` (R5, 8 epochs, schedule over 80). The probe predates the fixes below and runs the code of its time.

### Why the gate's gradient exploded

The gate writes the position after a date as $\delta_k = \delta_{k-1} + g_k (\tau_k - \delta_{k-1})$, with $g_k$ exact forward and the slope of $\mathrm{sigmoid}(d_k/\eta)$ backward ([The gate](#the-gate)). Call $p_k = \tau_k - \delta_{k-1}$ the planned trade. On a date where the band holds, $g_k$ = 0 forward, so the derivative of the new position in the held one is

$$
\large \frac{\partial \delta_k}{\partial \delta_{k-1}} = 1 + p_k \thinspace \frac{\mathrm{sigmoid}'(d_k/\eta)}{\eta} \thinspace \frac{\partial d_k}{\partial \delta_{k-1}}
$$

The gradient on an early position is the product of these factors over every date held since. A product of hundreds of numbers is stable only if each is close to 1, and these are not:
- **The planned trade points to the nearest edge.** Then the second term is positive and the factor is above 1. This happens whenever delta sits close to an edge, since the target lies between the position and delta. On the worst path of R5's spike, the band's upper half-width had shrunk to about 0. The factor was 1.11 on about 200 held dates, and that one path's gradient norm was 2.4e7.
- **The planned trade points away from it.** Then the factor is below 1, and below −1 once $\lvert p_k \rvert > 8\eta$, since $\mathrm{sigmoid}'$ is at most 1/4. A target at $\rho$ = 0.5 reaches that easily at $\eta$ = 0.01. That is R3.

The factor's size by case, at $\eta$ = 0.01 and $\rho$ = 0.5, for a position held 300 times in the band of `tests/unit/test_trades.py`:

| Case | Factor per held date, before | Gradient after 300 held dates, before | After the fix |
|---|--:|--:|--:|
| Delta on the upper edge, position 0.02 below it | 1.10 | 1.0e13 | 1 |
| Delta inside, position 0.001 below the upper edge | 0.26 | 4.5e-174 | 1 |

**How it was found.** I replayed the 80-epoch probe to the spike's batch and recomputed its gradient with one path cut at a time. As is, the norm was 9,649. With the gate's slope in the position cut it was 11.9, with the network's reading of the held position cut 9,444, and with the gate's slope in the cost cut 10,160. A floor on $\eta$ of $\lvert p_k \rvert / 8$ or $/4$, which bounds the second term, left it at 9,649: no bound on that term stops a factor of 1.1 from compounding.

**The fix.** In the position, the gate's slope reads the held position as a constant: $d_k$ is computed from a detached $\delta_{k-1}$ there. The slope still reaches the band's edges and the target, so the position still tells the edges that a trade was close. The factor above becomes exactly 1. The cost keeps the full slope, held position included. A cost is charged once per date, so that slope adds to the gradient instead of multiplying it. It is also the path by which a fee saved later reaches the earlier choices, the reason the gate exists. On the spike's batch the norm falls from 9,649 to 126. What is left is the gate's direct slope in the edges, summed over the dates, which the spike guard below clips.

**A second path, through the network.** The network reads the held position as one of its inputs, so its edges move with it, and through the gate's slope so does the next position. That puts a factor $1 + p_k \thinspace \mathrm{sigmoid}'(d_k/\eta)/\eta \cdot (-\partial e_k/\partial \delta_{k-1})$ back on every held date, with $e_k$ the nearest edge. It is harmless while the edges barely react to the position, and the first confirmation run at $\eta$ = 0.1 trained well for 29 epochs. Then the product overflowed: every layer's largest gradient was 1e32 to 4e33, and every later step was skipped ([B-050](../../.claude/BUGS.md#b-050)). So the network now reads the held position as a feature without a gradient through it. On every date the new position depends on the held one with a slope of exactly 1, on a held date, or 0, on a trade. Nothing can compound along the path, whatever the network learns. At the state where the norm overflowed, it is 241 after the fix.

### The new training step

```mermaid
flowchart TB
    START["Start: a constant band of the tuned half-width<br/>(best band_hedge on the training bank)"]
    BATCH["A full batch of 4,096 paths<br/>(n // batch_size per epoch, reshuffled)"]
    HEDGE["Hedge it through hedge_pnl<br/>(a held position passes its gradient on with a slope of exactly 1)"]
    W["w = the batch loss's 95% quantile, detached"]
    LOSS["cvar_loss(pnl, w, alpha)<br/>gradient = the mean over the tail paths"]
    BACK["backward: the gradient norm"]
    GUARD{"Spike guard"}
    SKIP["skip the step, count it"]
    CLIP["clip to 10 x the median<br/>of the last 50 kept norms"]
    ADAM["Adam step, constant lr"]
    START --> BATCH --> HEDGE --> W --> LOSS --> BACK --> GUARD
    GUARD -- "not finite" --> SKIP
    GUARD -- "above the cap (from the 20th kept step)" --> CLIP --> ADAM
    GUARD -- "otherwise" --> ADAM
    ADAM --> BATCH
```

### Each fix and why it works

**The threshold is the batch's quantile (R1).** At every step $w$ is set to the 95% quantile of the batch's losses, detached, and the step lowers $w + \mathbb{E}[(L - w)^+]/(1 - \alpha)$ at that $w$. The Rockafellar-Uryasev form has its minimum in $w$ at the VaR, so its slope in $w$ is 0 there, and leaving $w$ out of the gradient loses nothing. What remains is the slope of the tail term, $\mathbb{E}[\nabla L \cdot \mathbb{1}(L > w)]/(1 - \alpha)$: the mean gradient of the tail paths, the gradient of the batch's CVaR. The tail always holds the batch's worst 5%, about 205 paths, however fast the loss falls. A learned $w$ has nothing to add, so it is gone, with its learning rate and its start on the first batch. Validation still scores the exact CVaR.

**The start is the best constant band (R2).** Before the first step, `band_hedge` is tuned on the training bank under the run's costs and risk, over the test's grid of half-widths, and both band outputs start at the best one. The validation bank stays out of it. On the round 1 banks that is 0.1 shares under the fee and 0.075 under 1% alone. The tuned band trades to its edge, so with the target on and a starting $\rho$ the untrained network is that band only approximately. Epoch 0 is then the best constant band, and since the best epoch is kept, a run never returns a network worse than it on validation. The network still starts with the same band for every input. Training only has to learn where a band should differ from the constant one, which is a small change, not a 30-fold widening. `--init_half_width` sets a width by hand instead.

**A held date passes the gradient on unchanged (R3).** Above: the gate's slope in the position, and the network's reading of the position, both treat the held position as a constant.

**A spike guard stands before Adam (R5).** Adam divides each step by the square root of a running mean of squared gradients, its second moment. A gradient 1,000 times the usual size dominates that mean for hundreds of steps, which shrinks every later step to almost nothing, as in R3. The step that carries the spike is itself a jump of many learning rates in one direction, as in R5. So a step whose gradient norm is not finite is skipped, and from the 20th kept step on, a norm above 10 times the median of the last 50 kept steps is clipped to that level. A step with a zero gradient does not enter that median: with half the window at 0, the cap would be 0 and every later step clipped to nothing ([B-051](../../.claude/BUGS.md#b-051)). A cap relative to the run's own median needs no setting per cost, unlike round 3's fixed cap of 5.67, which was set from one run.

| Guard constant | Value | Why |
|---|---|---|
| `GUARD_WINDOW` | 50 kept steps | About 4 epochs of the full banks: long enough for a stable median, short enough to follow the norm as it falls during training. |
| `GUARD_WARMUP` | 20 kept steps | The median of a handful of steps would clip normal steps. |
| `GUARD_FACTOR` | 10 | In the confirmation runs, an epoch's largest step reached 4.6 times the epoch's mean norm. The median sits below the mean, so a clip at 5, the first setting, caught ordinary steps (the clipped steps in the table below). A spike is 1,000 to 1e16 times the median. A step at the cap raises Adam's second moment by about 10%, and its own step to under 2 learning rates. From about 30 times on, the raised second moment would slow every later step for hundreds of steps. |

**Full batches only (R4).** An epoch is `n // batch_size` full batches. The order is reshuffled every epoch, so the paths left out change from one epoch to the next.

**A freeze shows.** The history counts, per epoch, the steps with a zero gradient (`zero_grad_steps`), the steps skipped (`skipped_steps`) and clipped (`clipped_steps`), and the share of tail paths that never held a share (`tail_never_hedged`, the signature of R1). The progress bar warns when an epoch has zero-gradient steps, and `train-hedge` prints a warning at the end.

### What was removed, and why

Each fix replaced a setting instead of adding one, and the settings that round 3 left untested went too. `HedgeTrainConfig` lost six fields and gained one, `init_half_width`.

| Removed | What it was for | Why it went |
|---|---|---|
| `w_lr` | the learned threshold's Adam rate | $w$ is the batch's quantile. A learned $w$ lagged and emptied the tail (R1). |
| `w_lr_decay` | its cosine decay | the same |
| `lr_decay` | the network rate's cosine decay | Round 3's cosine had only taken `lr` to 0.0066-0.0095 when the runs collapsed, so it was never tested. The 8-epoch probe without the gate was stable at an almost constant 1e-2. A decay comes back only as its own measured step. |
| `gate_decay` | narrowing $\eta$ by a cosine, to sharpen the gate late in training | No run showed it helps, and a narrow $\eta$ makes the gate's slope steeper. |
| `grad_clip` | a fixed cap on the gradient norm | replaced by the spike guard, which needs no setting |
| `init_logit` | the band's starting logit | replaced by `init_half_width`, a width in shares or `"tuned"` |

The checkpoints of rounds 1 to 3 no longer load. `BandNetwork.load` and `HedgeTrainConfig.from_dict` refuse a file saved by an older version, rather than convert it. Their test reports and analyses stay with the runs. Their training and scoring are reproduced only by the code of their time, commit `20f7a85` (`git checkout 20f7a85`), and round 3's run script is kept as `notes/overnight_round3.ps1`.

### The confirmation runs

**Setting.** The round 1 banks, seed 1, 40 epochs at a constant `lr` of 1e-2, batches of 4,096, started at the tuned band (0.1 shares under the fee, 0.075 at 1%). The fee runs use a <span>$</span>0.05 fee on top of 1% at $\kappa$ = 0.003, with `--learn_target --init_rho 0.5`. Each network is scored on the test bank against bands tuned on the validation bank, trading to delta under the fee and to their edge at 1%, the stronger target in each case. The lead is the network's test CVaR minus Whalley-Wilmott's, with a paired bootstrap SE, so a positive lead means the network has the better tail.

| Run | Best validation CVaR loss ($), epoch | Worst after epoch 10 ($) | Steps skipped / clipped | Test CVaR 95% ($) | Lead over Whalley-Wilmott ($) | Trades per path | $\rho$ on trades, median (q10 to q90) | Pass |
|---|---|--:|---|--:|---|--:|---|---|
| Fee, gate $\eta$ = 0.1 | 4.674, epoch 35 | 4.900 | 0 / 1 | −4.688 | +1.64 ± 0.05 | 7.9 | 0.52 (0.37 to 0.85) | yes |
| Fee, gate $\eta$ = 0.01 | 5.577, epoch 12 | 6.681 | 0 / 1 | −5.657 | +0.67 ± 0.04 | 18.5 | 0.62 (0.33 to 0.71) | no, too noisy late |
| Fee, no gate | 4.860, epoch 12 | 5.146 | 0 / 0 | −4.904 | +1.43 ± 0.05 | 9.3 | 0.51 (0.43 to 0.73) | yes |
| 1% only | 3.636, epoch 30 | 3.705 | 0 / 2 | −3.666 | +0.95 ± 0.03 | 47.4 | 0.009 (0.007 to 0.048) | yes |

Under the fee, Whalley-Wilmott trading to delta scores −6.330 on the test bank, and the fixed band −6.554. At 1%, Whalley-Wilmott trading to its edge scores −4.613. No run had a zero-gradient step. These runs clipped at 5 times the median. An epoch's largest gradient norm reached 2.96 to 4.61 times the epoch's mean norm across the four runs, so the 4 clipped steps were ordinary steps at the edge, not spikes, and the factor is now 10. Every fee run's best is below round 3's best fee network, 5.70.

**Source.** `notes/overnight_experiments.ps1` (about 50 min) wrote `artifacts/runs/hedging/2026-12-14_confirm-stable/` (histories in `artifacts/runs/hedging/2026-12-14_confirm-stable/hist/`, reports in `artifacts/runs/hedging/2026-12-14_confirm-stable/report/`, one pass line per run in `artifacts/runs/hedging/2026-12-14_confirm-stable/status.txt`, from `notes/confirm_check.py`). The SEs and $\rho$ come from `artifacts/runs/hedging/2026-12-14_confirm-stable/rho_and_se.py` (about 5 min), output in `artifacts/runs/hedging/2026-12-14_confirm-stable/rho_and_se.txt`.

**What the table shows.**
- **No fee run collapses or freezes.** Round 3's best fee arm scored −5.948 on the test bank, with a lead of +0.38. The gate at $\eta$ = 0.1 scores −4.688, a lead of +1.64, with costs of <span>$</span>1.86 per path against Whalley-Wilmott's <span>$</span>2.16. Without the gate the network is close behind, at +1.43. At 1% the network matches round 3 (−3.655 then, −3.666 now).
- **$\eta$ = 0.01 is too narrow.** Its gradient never blows up, but the validation loss swings by up to <span>$</span>0.8 from one epoch to the next all run long. It is dropped from round 4's grid of $\eta$. It trades 18.5 times per path, more than twice the others. A narrow gate gives a gradient only to positions within a few hundredths of a share of an edge, so each batch sees a few large, noisy contributions.
- **$\rho$ moves the right way at 1%, but not clearly under the fee.** At 1%, $\rho$ starts at 0.006 and stays near 0, as it should. Under the fee it started at 0.5 and its median is still 0.51 to 0.62, with the gate as without it. The gate has not yet shown that it teaches $\rho$ ([B-046](../../.claude/BUGS.md#b-046-the-fee-trained-network-never-learns-its-target-output) stays open).
- **One seed only.** The gate at $\eta$ = 0.1 beats no gate by 0.22 on the test bank, but seed-to-seed spread in round 3 was about <span>$</span>0.3, so seeds decide it. Round 4 had no no-gate arm, so round 5 trains 4 no-gate seeds. They settle it: the gate is better by 0.24 over 4 seeds each ([Round 5](#round-5-the-start-of-rho-the-gate-and-longer-training-draft)).

**A first round failed, and found [B-050](../../.claude/BUGS.md#b-050).** In the first round (`artifacts/runs/hedging/2026-12-14_confirm-stable/v1`), before the network's position input was detached, the gated run at $\eta$ = 0.1 reached 4.719 at epoch 26, then had an infinite gradient on every step from epoch 30 on. The other three runs passed or failed as in the table, within about <span>$</span>0.05.

## Round 4: the network leads at every cost (draft)

> **Draft.** Information first, wording later: this section is rewritten with the rest of the hedging docs once the model is done ([`.claude/PLAN.md`, Hedging rebuild](../../.claude/PLAN.md#hedging-rebuild)).

Round 4 trains the gated network with the stable training over seeds and gate widths, and checks it against the good-hedger list of the plan. The network has the best test CVaR at every cost, by 23 to 35 SEs, and loses no bucket. Its mean P&L and std are within 10% of the best band's. At 1% it pays more in costs than Whalley-Wilmott. Under the fee, $\rho$ grows only at the widths that score worse.

**Setting.** The round 1 banks, 50 epochs at a constant `lr` of 1e-2, batches of 4,096, started at the tuned band, `--learn_target`, seeds 1-4. Three costs: the fee (<span>$</span>0.05 on top of 1%, $\kappa$ = 0.003, `--init_rho 0.5`), 1% alone and 0.1% alone. Each cost is trained at $\eta$ = 0.03, 0.1 and 0.3, so 36 runs. Each network is scored on the test bank against bands tuned on the validation bank. The best band is the one with the best test CVaR. That is Whalley-Wilmott at every cost, trading to delta under the fee and to its edge at 1% and 0.1%. The lead is the network's test CVaR minus Whalley-Wilmott's, with a paired bootstrap SE, so a positive lead means the network has the better tail.

### Test results

The network's rows are means over the 4 seeds. The seed sd is the standard deviation of the 4 test CVaRs.

| Cost, hedger | Test CVaR 95% ($) | Seed sd ($) | Lead over Whalley-Wilmott, range over seeds ($) | Mean P&L ($) | Std ($) | Costs ($) | Trades per path |
|---|--:|--:|---|--:|--:|--:|--:|
| Fee, Whalley-Wilmott to delta | −6.330 | | | −2.149 | 1.697 | 2.161 | 7.6 |
| Fee, network $\eta$ = 0.03 | −4.981 | 0.068 | +1.27 to +1.41 | −2.249 | 1.307 | 2.270 | 12.5 |
| **Fee, network $\eta$ = 0.1** | **−4.655** | 0.017 | **+1.66 to +1.70** | −1.898 | 1.467 | 1.918 | 9.3 |
| Fee, network $\eta$ = 0.3 | −4.701 | 0.019 | +1.61 to +1.66 | −1.649 | 1.622 | 1.668 | 6.1 |
| 1%, Whalley-Wilmott to edge | −4.613 | | | −1.597 | 1.308 | 1.612 | 45.6 |
| 1%, network $\eta$ = 0.03 | −3.679 | 0.005 | +0.93 to +0.94 | −1.739 | 1.029 | 1.756 | 49.0 |
| 1%, network $\eta$ = 0.1 | −3.666 | 0.008 | +0.94 to +0.96 | −1.705 | 1.041 | 1.722 | 51.3 |
| **1%, network $\eta$ = 0.3** | **−3.655** | 0.004 | **+0.95 to +0.96** | −1.659 | 1.086 | 1.677 | 51.6 |
| 0.1%, Whalley-Wilmott to edge | −1.545 | | | −0.316 | 0.498 | 0.324 | 115.5 |
| 0.1%, network, each $\eta$ | −1.314 to −1.315 | 0.001 to 0.002 | +0.23 | −0.308 to −0.311 | 0.513 to 0.517 | 0.318 to 0.320 | 105 to 108 |

The paired SE of a lead is about 0.05 under the fee, 0.03 at 1% and 0.01 at 0.1%. Under the fee the fixed band to delta scores −6.554, with 4.8 trades per path.

- **The fee result held over seeds.** Round 3's best fee arm scored −5.948. The confirmation's single gated seed scored −4.688, and the 4 seeds at $\eta$ = 0.1 now average −4.655.
- **Under proportional costs the gate changes nothing.** The networks match round 3 (−3.655 at 1%, −1.314 at 0.1%), and $\eta$ moves the CVaR by about a cent at 1% and not at all at 0.1%.
- **$\eta$ = 0.03 is the worst width under the fee.** It trades most, and its runs are the noisiest (below).
- **$\eta$ = 0.1 against 0.3 under the fee is a trade-off.** $\eta$ = 0.1 has the better tail, by 0.05. $\eta$ = 0.3 trades less, pays less and has the better mean.

### Stability

No run has a zero-gradient or a skipped step. 12 steps are clipped over the 36 runs, and the largest gradient norm in any run is 39.6. The criterion is no epoch after epoch 10 more than <span>$</span>0.5 above the run's best validation loss.

| Arm | Best validation CVaR loss ($) | Worst rise after epoch 10 ($) | Runs that pass |
|---|---|---|---|
| Fee, $\eta$ = 0.03 | 4.798 to 4.975 | 0.37 to 0.72 | 1 of 4 |
| Fee, $\eta$ = 0.1 | 4.599 to 4.657 | 0.24 to 0.32 | 4 of 4 |
| Fee, $\eta$ = 0.3 | 4.658 to 4.710 | 0.21 to 0.94 | 3 of 4 |
| 1%, each $\eta$ | 3.613 to 3.638 | 0.04 to 0.10 | 12 of 12 |
| 0.1%, each $\eta$ | 1.304 to 1.306 | 0.01 to 0.02 | 12 of 12 |

- **$\eta$ = 0.03 is noisy all run long.** Its validation loss swings between 4.8 and 5.5, as $\eta$ = 0.01 did in the confirmation runs, only less.
- **One $\eta$ = 0.3 run failed on a single epoch.** Seed 2 went from 4.81 to 5.65 at epoch 28, because its costs rose from 1.60 to 2.17. Its largest gradient norm that epoch was 8.4, about 7 times the run's median of 1.24 and below the spike guard's clip at 10 medians, so no step was clipped. It recovered the next epoch, stayed 0.1 to 0.2 above its best, and its saved best (epoch 18) scores −4.718 on the test bank.
- **Best epochs come late under the fee and at 1%.** Most fall at epochs 37 to 50, so these networks may still be improving at 50 epochs. Round 5 trains seeds 1 and 2 for 75 epochs and gains nothing on the test bank ([Round 5](#round-5-the-start-of-rho-the-gate-and-longer-training-draft)). At 0.1% most fall at epochs 19 to 37.

### No bucket is lost

The test paths are split into 18 buckets: 3 maturity terciles (split at 182 and 274 days), 3 volatility terciles (at 20.0% and 25.0%), and $S_0/K$ below 1 or at least 1. That gives about 1,100 paths per bucket on average. A bucket is lost when the network's lead there is more than 2 SEs below 0.

No network loses a bucket, against either band. The weakest bucket is still won by 3.8 to 7.7 SEs. Its lead over Whalley-Wilmott is +1.0 to +1.6 under the fee, +0.65 to +0.69 at 1% and +0.21 to +0.24 at 0.1%. At 1% the weakest bucket depends on the baseline. Against Whalley-Wilmott it is the shortest maturities at the lowest volatility with $S_0/K$ below 1, in 12 of 12 runs. Against the fixed band it is the middle maturities at the highest volatility with $S_0/K$ at least 1, in 11 of 12 runs. A bucket's CVaR rests on about 55 tail paths, so its SE is 3 to 6 times the family's, and this check has less power than the family's.

### $\rho$ on the trades

| Cost | $\eta$ = 0.03 | $\eta$ = 0.1 | $\eta$ = 0.3 |
|---|---|---|---|
| Fee, started at 0.5 | 0.56 to 0.71 | 0.46 to 0.50 | 0.65 to 0.78 |
| 1% | 0.022 to 0.054 | 0.011 to 0.013 | 0.007 to 0.011 |
| 0.1% | 0.009 to 0.014 | 0.009 to 0.012 | 0.007 to 0.013 |

Each cell is the range over seeds of the median $\rho$ on the network's test trades.

- **Under the fee, the gate moves $\rho$ at $\eta$ = 0.03 and 0.3.** From its start of 0.5, the median rises to 0.56 to 0.71 at $\eta$ = 0.03. At $\eta$ = 0.3 all 4 seeds end near 0.7, with q10 at 0.45 to 0.60. It is the first time $\rho$ visibly grows under a fee ([B-046](../../.claude/BUGS.md#b-046-the-fee-trained-network-never-learns-its-target-output)).
- **At $\eta$ = 0.1, $\rho$ stays at its start.** Yet this width has the best tail. Whether $\rho$ is held by its start or has a flat optimum near 0.5 was open. Round 5 sweeps the start: $\rho$ leaves it and the optimum is flat between about 0.45 and 0.7 ([Round 5](#round-5-the-start-of-rho-the-gate-and-longer-training-draft)).
- **Under proportional costs $\rho$ stays near 0, as it should.**

### $\eta$ = 0.3 against $\eta$ = 0.1 under the fee, path by path

The table above compares the two widths by their seed means. Scored on the same test paths, each seed's pair of networks also gives a paired bootstrap SE for every gap, and the tail beyond 95% can be compared. The values are seed means. A gap is $\eta$ = 0.3 minus $\eta$ = 0.1, so a positive gap on a P&L quantity means $\eta$ = 0.3 is better. The pooled gap treats the 4 seeds' paths as one sample.

| Quantity | $\eta$ = 0.1 ($) | $\eta$ = 0.3 ($) | Gap, pooled ($) | Gap, range over seeds ($) |
|---|--:|--:|--:|---|
| Mean P&L | −1.898 | −1.649 | +0.248 ± 0.004 | +0.21 to +0.31 |
| Std | 1.467 | 1.622 | +0.155 ± 0.004 | +0.09 to +0.22 |
| VaR 95% | −4.042 | −4.028 | +0.015 ± 0.012 | −0.06 to +0.07 |
| CVaR 95% | −4.655 | −4.701 | −0.045 ± 0.016 | −0.09 to −0.02 |
| CVaR 99% | −5.674 | −5.804 | −0.132 ± 0.040 | −0.22 to −0.08 |

On the pooled paths, the worst 0.1% of P&Ls starts at −6.52 for $\eta$ = 0.1 and −6.76 for $\eta$ = 0.3. The median is −2.02 and −1.78, and the best 5% starts at +0.73 and +1.25.

- **The mean gain is the fees saved.** $\eta$ = 0.3 trades a third less (6.1 trades per path against 9.3), and its costs are lower by <span>$</span>0.25, the same as the mean's gain.
- **The 95% tail gap is small but real.** It is 2.8 pooled SEs, and $\eta$ = 0.3 is behind on every seed. The VaR at 95% is a tie, so the gap sits beyond it.
- **The gap grows deeper in the tail.** <span>$</span>0.05 at 95%, <span>$</span>0.13 at 99%, <span>$</span>0.24 at the worst 0.1%.
- **Part of the higher std is upside.** The best 5% of paths gain <span>$</span>0.52. On each seed, $\eta$ = 0.3 has the better P&L on 55 to 62% of the paths. Both widths have a lower std than Whalley-Wilmott, 1.697.
- **Which width is better depends on how the mean is weighed against the tail.** Both networks are trained on CVaR 95%, and $\eta$ only shapes the gradient, yet $\eta$ = 0.3 lands on a cheaper point of that trade-off. Round 6 (`.claude/PLAN.md`, Hedging rebuild) trains $\eta$ = 0.1 at a lower CVaR level, to see whether it reaches $\eta$ = 0.3's mean with a better tail.

**Source.** `artifacts/runs/hedging/2026-12-19_round4/analysis/eta_paired.py` (about 10 min, 400 resamples), output in `artifacts/runs/hedging/2026-12-19_round4/analysis/eta_paired.txt`.

### Against the good-hedger list

The list is in [`.claude/PLAN.md`, Hedging rebuild](../../.claude/PLAN.md#hedging-rebuild). The mean P&L and std count as no worse within 10% of the best band's. A CVaR-trained hedger gives up a little mean or std for its tail, and the tolerance accepts that while it stays small.

| Criterion | Fee, $\eta$ = 0.1 | Fee, $\eta$ = 0.3 | 1% | 0.1% |
|---|---|---|---|---|
| Best test CVaR, by more than the paired SE | yes | yes | yes | yes |
| Mean P&L within 10% | yes, better | yes, better | yes, 4-9% worse | yes, better |
| Std within 10% | yes, lower | yes, lower | yes, lower | yes, 3-4% higher |
| Costs no worse | yes | yes | **no**, 1.68 to 1.76 against 1.612 | yes |
| Trades no worse | **no**, 9.3 against 7.6 | yes | **no**, 49 to 52 against 45.6 | yes |
| No bucket clearly lost | yes | yes | yes | yes |
| Seeds agree, no rise over <span>$</span>0.5 | yes | **no**, 3 of 4 | yes | yes |
| $\rho$ above 0.5 under the fee, below 0.1 at 1% | **no**, about 0.49 | yes | yes | |

**Source.** `notes/overnight_round4.ps1` (about 8 h) wrote `artifacts/runs/hedging/2026-12-19_round4/` (histories in `artifacts/runs/hedging/2026-12-19_round4/hist/`, reports in `artifacts/runs/hedging/2026-12-19_round4/report/`, one pass line per run in `artifacts/runs/hedging/2026-12-19_round4/status.txt`, from `notes/confirm_check.py`). The SEs, buckets and $\rho$ come from `artifacts/runs/hedging/2026-12-19_round4/analysis/round4_analysis.py` (over an hour, not timed), output in `artifacts/runs/hedging/2026-12-19_round4/analysis/round4_analysis.txt`.

## Round 5: the start of $\rho$, the gate and longer training (draft)

> **Draft.** Information first, wording later: this section is rewritten with the rest of the hedging docs once the model is done ([`.claude/PLAN.md`, Hedging rebuild](../../.claude/PLAN.md#hedging-rebuild)).

Round 5 answers three questions left by round 4. Under the fee at $\eta$ = 0.1, does $\rho$ stay at 0.5 because it starts there? Does the gate beat no gate over several seeds? Do the networks whose best epochs came late gain from longer training? In short: $\rho$ leaves its start and the tail is flat in it, the gate wins by 0.24, and 75 epochs gain nothing over 50.

**Setting.** As in round 4: the round 1 banks, a constant `lr` of 1e-2, batches of 4,096, started at the tuned band, `--learn_target`. The fee is <span>$</span>0.05 on top of 1%, with $\kappa$ = 0.003. 26 runs:
- **Start of $\rho$.** Fee, $\eta$ = 0.1, `--init_rho` 0.1, 0.3, 0.7 and 0.85 (round 4 had 0.5), seeds 1-4, 50 epochs.
- **No gate.** Fee, `--init_rho 0.5`, no `--gate_width`, seeds 1-4, 50 epochs.
- **Long.** 75 epochs, seeds 1-2, for each cost's best round 4 arm: fee at $\eta$ = 0.1, 1% at $\eta$ = 0.3, 0.1% at $\eta$ = 0.1. Only the loop length depends on `--epochs`, so the first 50 epochs repeat round 4's run of the same seed.

Each network is scored on the test bank against bands tuned on the validation bank, as in round 4. The best band is again Whalley-Wilmott at every cost: −6.330 under the fee (to delta), −4.613 at 1% and −1.545 at 0.1% (to the edge). The lead is the network's test CVaR minus Whalley-Wilmott's, so a positive lead means the network has the better tail. The bootstrap SEs and the bucket check were not rerun for round 5. The paired SE of a lead is taken from round 4: about 0.05 under the fee, 0.03 at 1% and 0.01 at 0.1%.

### The start of $\rho$

Fee, $\eta$ = 0.1, 4 seeds per start. The CVaR is the mean of the 4 seeds' test CVaRs, and $\rho$ is the median $\rho$ on each network's test trades, one value per seed.

| Start of $\rho$ | Test CVaR 95% ($) | Seed sd ($) | Lead ($) | Mean P&L ($) | Std ($) | Costs ($) | Trades per path | Median $\rho$ on trades, seeds 1-4 |
|---|--:|--:|--:|--:|--:|--:|--:|---|
| 0.1 | −4.665 | 0.023 | +1.665 | −1.915 | 1.433 | 1.937 | 9.2 | 0.48, 0.52, 0.70, 0.33 |
| 0.3 | −4.688 | 0.028 | +1.642 | −1.888 | 1.449 | 1.909 | 8.8 | 0.49, 0.49, 0.69, 0.71 |
| 0.5 (round 4) | −4.655 | 0.017 | +1.675 | −1.898 | 1.467 | 1.918 | 9.3 | 0.46 to 0.50 |
| 0.7 | −4.687 | 0.030 | +1.643 | −1.824 | 1.484 | 1.846 | 7.7 | 0.68, 0.73, 0.68, 0.65 |
| 0.85 | −4.667 | 0.044 | +1.663 | −1.866 | 1.480 | 1.890 | 8.8 | 0.47, 0.48, 0.72, 0.46 |

- **$\rho$ leaves its start.** From 0.1 the median rises to 0.33-0.70, from 0.85 it falls to 0.46-0.72. Every start ends between 0.33 and 0.73, so the gate does pass a gradient to $\rho$. The q10 to q90 range on the trades is wide, from about 0.1-0.5 up to 0.8-0.9.
- **The tail is flat in $\rho$.** The five starts score within 0.033 of each other, about the seed sd and below the paired SE of 0.05. Round 4's 0.5 is as good as any.
- **A start at 0.7 trades least.** 7.7 trades and <span>$</span>1.85 of costs per path, against 9.3 and <span>$</span>1.92 from 0.5, for the same tail. On 4 seeds this is a hint, not a result. It would close the trade gap to Whalley-Wilmott (7.6) on the good-hedger list.
- **All 16 runs pass** the stability check. Best validation losses 4.59 to 4.70, best epochs 34 to 50, no zero-gradient or skipped step, 2 clipped steps in all, largest gradient norm 40.3.

### The gate against no gate

Fee, start of $\rho$ 0.5, 4 seeds each, 50 epochs.

| Arm | Test CVaR 95% ($) | Seed sd ($) | Lead ($) | Std ($) | Costs ($) | Trades per path | Median $\rho$ on trades | Best epochs | Runs that pass |
|---|--:|--:|--:|--:|--:|--:|---|---|---|
| Gate, $\eta$ = 0.1 (round 4) | −4.655 | 0.017 | +1.675 | 1.467 | 1.918 | 9.3 | 0.46 to 0.50 | 37 to 50 | 4 of 4 |
| No gate | −4.892 | 0.052 | +1.438 | 1.649 | 1.829 | 8.9 | 0.47 to 0.53 | 4 to 21 | 2 of 4 |

- **The gate wins by 0.24.** About 5 paired SEs, and the seeds do not overlap: the gate's worst seed scores −4.669, no gate's best −4.831.
- **Without the gate $\rho$ stays at its start.** Its q10 is 0.34 to 0.48 and its q90 0.65 to 0.73 over the seeds, against roughly 0.1 to 0.9 with the gate.
- **Without the gate the runs peak early and drift.** Best epochs 4 to 21. Seeds 2 and 4 fail the stability check, reaching up to 1.0 and 1.1 above their best validation loss after epoch 10.
- **Seed 1 reproduces.** The no-gate seed 1 scores −4.904, as the single no-gate seed of the stable-training check did ([Stable training under a fee](#stable-training-under-a-fee-draft)).

### 75 epochs against 50

Seeds 1 and 2, mean of the two test CVaRs. The 50-epoch column is round 4's runs of the same seeds.

| Cost, arm | 50 epochs ($) | 75 epochs ($) | Best epochs at 75 |
|---|--:|--:|---|
| Fee, $\eta$ = 0.1 | −4.650 | −4.635 | 55, 46 |
| 1%, $\eta$ = 0.3 | −3.656 | −3.654 | 73, 75 |
| 0.1%, $\eta$ = 0.1 | −1.315 | −1.314 | 59, 32 |

- **Nothing is gained.** The changes are 0.015, 0.002 and 0.001, each below its paired SE. 50 epochs are enough.
- **At 1% the best epochs at 73 and 75 are noise.** From epoch 46 on the validation loss is flat and moves up and down by 1 to 4 cents between epochs, so the best epoch lands wherever the noise dips.
- **All 6 runs pass** the stability check.

### What changes

Nothing on the good-hedger list of round 4. The gate stays, $\rho$ keeps its start of 0.5, and training stays at 50 epochs. The gaps left are the trades under the fee at $\eta$ = 0.1 (9.3 against 7.6) and the costs and trades at 1%.

**Source.** `notes/overnight_round5.ps1` (about 6.5 h of compute) wrote `artifacts/runs/hedging/2026-12-19_round5/` (histories in `artifacts/runs/hedging/2026-12-19_round5/hist/`, reports in `artifacts/runs/hedging/2026-12-19_round5/report/`, one pass line per run in `artifacts/runs/hedging/2026-12-19_round5/status.txt`, from `notes/confirm_check.py`). The tables come from `artifacts/runs/hedging/2026-12-19_round5/analysis/summary.py`, and $\rho$ on the trades from `artifacts/runs/hedging/2026-12-19_round5/analysis/rho.py` (not timed), output in `artifacts/runs/hedging/2026-12-19_round5/analysis/rho.txt`.

## Round 6: the gate's width against the CVaR level (draft)

> **Draft.** Information first, wording later: this section is rewritten with the rest of the hedging docs once the model is done ([`.claude/PLAN.md`, Hedging rebuild](../../.claude/PLAN.md#hedging-rebuild)).

Under the fee, round 4 left a trade-off between the gate's widths. $\eta$ = 0.3 has a mean P&L <span>$</span>0.25 better than $\eta$ = 0.1, for a CVaR 95% <span>$</span>0.05 worse ([$\eta$ = 0.3 against $\eta$ = 0.1 under the fee, path by path](#eta--03-against-eta--01-under-the-fee-path-by-path)). Round 6 asks whether that preference belongs in the objective. A CVaR at a lower level $\alpha$ averages more of the paths, so it weighs the mean more. If $\eta$ = 0.1 trained at a lower $\alpha$ reaches $\eta$ = 0.3's mean with a better tail, the level is the knob. Otherwise $\eta$ = 0.3 is the better hedger. In short: it is not the knob, and $\eta$ = 0.3 trained at 95% stays the best balance.

**Setting.** As in round 4: the round 1 banks, 50 epochs at a constant `lr` of 1e-2, batches of 4,096, started at the tuned band, $\rho$ started at 0.5. The fee is <span>$</span>0.05 on top of 1%, with $\kappa$ = 0.003. 16 runs: $\eta$ = 0.1 and 0.3, trained at $\alpha$ = 0.9 and 0.8, seeds 1-4. Round 4 already has $\alpha$ = 0.95 for both widths, with the same settings. Each run keeps its best epoch by its own $\alpha$. Every network is then scored at CVaR 95% on the 20,000 test paths, so the six arms share one yardstick.

### Test results

The values pool the 4 seeds' test paths, 80,000 P&Ls per arm.

| Arm | CVaR 95% ($) | CVaR 99% ($) | VaR 95% ($) | Mean P&L ($) | Std ($) | Trades per path, seeds 1-4 |
|---|--:|--:|--:|--:|--:|---|
| $\eta$ = 0.1, $\alpha$ = 0.95 (round 4) | −4.656 | −5.674 | −4.044 | −1.898 | 1.468 | 8.6 to 9.8 |
| **$\eta$ = 0.3, $\alpha$ = 0.95 (round 4)** | −4.701 | −5.805 | −4.029 | **−1.649** | 1.623 | 5.9 to 6.5 |
| $\eta$ = 0.1, $\alpha$ = 0.9 | −4.711 | −5.839 | −4.012 | −1.809 | 1.506 | 6.8 to 9.0 |
| $\eta$ = 0.3, $\alpha$ = 0.9 | **−4.642** | −5.716 | −3.999 | −1.806 | 1.486 | 7.8 to 8.8 |
| $\eta$ = 0.1, $\alpha$ = 0.8 | −4.776 | −5.937 | −4.058 | −1.725 | 1.592 | 6.6 to 8.1 |
| $\eta$ = 0.3, $\alpha$ = 0.8 | −4.777 | −5.940 | −4.036 | −1.762 | 1.513 | 5.7 to 8.4 |

On the same paths, each arm minus $\eta$ = 0.3 at $\alpha$ = 0.95, with a paired bootstrap SE. A positive gap means the arm is better.

| Arm | Gap in CVaR 95% ($) | Gap in CVaR 99% ($) | Gap in mean P&L ($) |
|---|--:|--:|--:|
| $\eta$ = 0.1, $\alpha$ = 0.95 | +0.045 ± 0.016 | +0.132 ± 0.040 | −0.248 ± 0.004 |
| $\eta$ = 0.1, $\alpha$ = 0.9 | −0.011 ± 0.016 | −0.033 ± 0.037 | −0.160 ± 0.004 |
| $\eta$ = 0.3, $\alpha$ = 0.9 | +0.059 ± 0.015 | +0.090 ± 0.036 | −0.156 ± 0.004 |
| $\eta$ = 0.1, $\alpha$ = 0.8 | −0.075 ± 0.017 | −0.132 ± 0.043 | −0.075 ± 0.004 |
| $\eta$ = 0.3, $\alpha$ = 0.8 | −0.076 ± 0.016 | −0.135 ± 0.040 | −0.112 ± 0.004 |

Every arm keeps the lead over the bands of round 4. The test bank's best bands score −6.330 (Whalley-Wilmott, to delta) and −6.554 (the fixed band, to delta), against −4.64 to −4.78 for the six arms.

- **$\eta$ = 0.1 at a lower $\alpha$ never reaches $\eta$ = 0.3's mean.** At $\alpha$ = 0.9 it is <span>$</span>0.16 short, for a tail that ties. At $\alpha$ = 0.8 it is <span>$</span>0.075 short, for a tail <span>$</span>0.075 worse.
- **The level is not a mean-against-tail knob between 0.8 and 0.95.** For $\eta$ = 0.3 the mean gets worse as $\alpha$ falls: −1.649 at 0.95, −1.806 at 0.9, −1.762 at 0.8. At 0.8 both widths also lose about <span>$</span>0.075 of CVaR 95%.
- **The mean follows the trades.** The mean P&L is close to minus the costs, and the costs follow the trade count. The 4 seeds of $\eta$ = 0.3 at $\alpha$ = 0.95 all reach a solution with about 6 trades per path and a median $\rho$ on the trades of 0.65 to 0.78. The runs at a lower $\alpha$ mostly trade 7 to 9 times, with a median $\rho$ of 0.40 to 0.58. The three of them that trade least, 5.7 to 6.8 times, come within 3 cents of its mean or beat it.
- **$\eta$ = 0.3 at $\alpha$ = 0.9 has the best tail of the six,** 0.059 better than at 0.95 (about 4 SEs), for a mean <span>$</span>0.16 worse. A tail-first hedger would pick it. It is no part of the default.
- **15 of 16 runs pass** the stability check. No zero-gradient or skipped step, 8 clipped steps in all. $\eta$ = 0.3 at $\alpha$ = 0.8, seed 3, fails it: its best epoch is 7, then the validation loss drifts up by <span>$</span>0.63 until epoch 29 and comes back to within <span>$</span>0.05 of its best by epoch 50. $\eta$ = 0.3 at $\alpha$ = 0.8, seed 4, has the largest gradient norm, 142, 53 times its median, and passes.

### What changes

$\eta$ = 0.3 becomes the default width (`GATE_WIDTH`), still a flag (`--gate_width`). It is also round 4's best width at 1% and ties at 0.1%. The network always trains through the gate, so the hard decision is gone from the network and the baselines alone keep it. The target is always on, since every run since round 3 trains it: $\rho$ starts at 0.5 under a fee and at 0.006 otherwise. Older checkpoints no longer load. The gated networks of rounds 4 to 6 were saved again in the current format and score bit for bit as before. The others, rounds 1 to 3 and round 5's ungated runs, keep their test reports. Training stays at $\alpha$ = 0.95.

**Source.** `notes/overnight_round6.ps1` (about 3.5 h) wrote `artifacts/runs/hedging/2026-12-21_round6/` (histories in `artifacts/runs/hedging/2026-12-21_round6/hist/`, reports in `artifacts/runs/hedging/2026-12-21_round6/report/`, one pass line per run in `artifacts/runs/hedging/2026-12-21_round6/status.txt`, from `notes/confirm_check.py`). The tables, $\rho$ and the trades come from `artifacts/runs/hedging/2026-12-21_round6/analysis/round6_paired.py` (not timed, 400 resamples), output in `artifacts/runs/hedging/2026-12-21_round6/analysis/round6_paired.txt`.

## The building blocks

Three small files hold the pieces of a hedge that training, testing and the baselines all use:
- **Risk measures** (`risk.py`): CVaR, the entropic risk and the variance, below.
- **Costs** (`costs.py`): a proportional rate on the dollars traded plus a fixed fee per trade, the fee straight-through as above.
- **Settlement** (`settlement.py`): in cash, the hedger pays $K - S$ and closes its $\delta$ shares. By delivery, it pays $K$ for a share worth $S$ and closes the $\delta + 1$ shares left. A put exercised before expiry is always in the money, since the boundary lies below the strike. A put that is out of the money at expiry lapses, leaving only the closing trade.

Keeping each in one file means "trained on CVaR" and "scored on CVaR" are the same number, since both steps call the same function. The two settlements give the same P&L before costs and differ only in the cost of closing the position, so the choice is a flag rather than a design fork. Deep in the money a put hedge holds about −1 share. Delivery then closes almost nothing, while cash settlement buys back about one share. So under costs physical settlement is cheaper, exactly on the paths that are exercised.

### The risk measures

A hedging strategy gives one P&L per path, so it is judged by a summary of their distribution. Write $L = -\mathrm{PL}$ for the loss. The measures below are losses to minimize, except CVaR as reported, which stays on the P&L scale like every CVaR in the project's results (higher is better).

| Measure | Definition | What it penalizes | Role |
|---|---|---|---|
| CVaR at level $\alpha$ | the average of the worst $1 - \alpha$ share of P&Ls | only the tail, and how deep it goes | the default objective and the reported metric, at $\alpha$ = 95% |
| Entropic risk | $\frac{1}{\lambda} \ln \mathbb{E}\big[e^{-\lambda \mathrm{PL}}\big]$ | every loss, more than linearly in its size | an alternative objective, $\lambda$ sets the risk aversion |
| Variance | $\mathbb{E}\big[(\mathrm{PL} - \mathbb{E}[\mathrm{PL}])^2\big]$ | gains as much as losses | the classic quadratic criterion, kept as a reference |

**CVaR is the default** because it measures what a seller fears, how much is lost in the bad cases. The variance treats a $3 gain as just as bad as a $3 loss. The VaR only says where the bad cases start, not how bad they are. CVaR at 95% is also the level of every earlier result, so the rebuild stays comparable with them.

**CVaR is trained through the Rockafellar-Uryasev form.** "The average of the worst 5%" needs a sort, which gives a poor training signal. Rockafellar and Uryasev (2000) showed that

$$
\large \mathrm{CVaR}_\alpha(L) = \min_w \left\lbrace  w + \frac{\mathbb{E}\big[(L - w)^+\big]}{1 - \alpha} \right\rbrace 
$$

and that the minimizing $w$ is the VaR. So each training step sets $w$ to the VaR of the batch's losses and lowers the expression at that $w$. Its gradient is then the mean gradient of the batch's tail paths ([Each fix and why it works](#each-fix-and-why-it-works)). Until the fee runs, $w$ was a trainable number with its own learning rate. Under a fee it lagged behind a loss falling by dollars per epoch, emptied the tail and froze the network ([B-043](../../.claude/BUGS.md#b-043)).

**A fractional tail counts the edge path for its share.** With $n$ paths the tail holds $(1 - \alpha) n$ of them, which is often not a whole number. Rounding up to a whole number of paths, as the legacy metric did, makes the reported CVaR differ from the minimum of the training form by up to one path's share. Counting the edge path for the fraction inside the tail makes the two equal at every batch size. When the tail is a whole number of paths, as with 2,000 paths at 95%, both definitions give the plain average of the worst ones.

**The entropic risk is the alternative.** It uses every path, so its gradient is less noisy than CVaR's, which comes from about 5% of the batch. But it has no reading as plain as "the average of the worst 5%", so it is not the reported metric. $e^{-\lambda \mathrm{PL}}$ overflows on a large loss, so the mean is taken in log space (`logsumexp`).

**The variance is a reference.** It is the quadratic hedging criterion of the textbooks, and its square root is what the earlier results called the hedging error. It is not the default because it penalizes gains.

## The pipeline

The pipeline has three steps, as for the tree surrogate:
1. **Dataset** (`generate_hedge_dataset.py`) simulates the paths, draws one contract per path, and computes the premium (the surrogate's price at $t_0$), the surrogate's delta and gamma per day, and $\tau$. It saves them with the metadata that produced them (seeds, ranges, surrogate checkpoint, exercise method).
2. **Training** (`hedge_training.py`, run as `python main.py train-hedge`) trains the band network on a dataset.
3. **Testing** (`hedge_evaluation.py`, run as `python main.py test-hedge`) scores the network and every baseline (no hedge, surrogate delta, a fixed band, the Whalley-Wilmott band) on a test dataset with its own seed.

Every hedger is tested on the same paths, so their differences come from the hedging and not from the draw of paths. The two bands are tuned on a validation dataset, on the risk measure the network is trained on and at the costs they are tested at, so each is the best of its family for that test. `test-hedge` reads the costs and the risk measure from the network's checkpoint. By default the test therefore runs at the training settings, and a flag changes one of them.

| Fixed when the dataset is generated | Chosen at train or test time |
|---|---|
| Paths (daily), contracts, premiums | Rebalancing frequency (weekly dates are a subset of the daily ones) |
| Surrogate delta and gamma per day | Cost rates $\varepsilon$ and $f$, and $\kappa$ |
| $\tau$, from the chosen method | Settlement, risk measure, $\alpha$ or $\lambda$ |
| Metadata | Network size, learning rate, the gate's width, the target and its start |

**Why three steps.** Every choice can be changed at its own step without redoing the others. One dataset serves many experiments, and a policy can be tested at costs it wasn't trained on. Computing the surrogate features once matters, because 50,000 paths × 365 days is about 18 million surrogate queries. The last week before expiry is outside the surrogate's domain ($T$ ≥ 1 week) and goes to its tree route, which takes most of the generation time. It is paid once ([Dataset checks](hedging-results.md#dataset-checks)).

**Which delta the baselines use.** In the evaluation, every baseline built on delta uses the surrogate's, the one stored in the bank. The tree delta hedge appears only in [Baseline checks](hedging-results.md#baseline-checks), on a small bank. The numbers below are approximate: they size the effects, they are not measurements of this choice.
- **It is the hedger's model.** The band network is centred on the surrogate delta, and the premium is the surrogate's price. With the same delta, a baseline differs from the network only by what the network learned.
- **Its error is far below what the P&L can show.** Against a 4000-step tree, the surrogate's delta is off by about 8.9 × 10⁻⁵ shares on average, and by about 13 × 10⁻⁵ near the money ([surrogate.md](surrogate.md#accuracy-on-the-test-grid)). That is roughly 6 times the error of its 1000-step teacher, which was measured on other puts and against a 20000-step tree ([surrogate.md](surrogate.md#the-teacher-a-1000-step-binomial-tree)). A one-day move is about $\sigma \sqrt{1/365}$ of the price, 1.05% at 20% volatility, so about $1.05 for a $100 stock. An error of 10⁻⁴ shares then costs about $0.0001 a day, next to a daily hedge's own std P&L of about $0.40 ([Dataset checks](hedging-results.md#dataset-checks)).
- **Tree deltas along every path are costly.** The existing banks have a mean exercise day of about 192, so a 10,000-path bank needs about 1.9 million tree prices. If the deltas come from 1000-step trees, at the measured 3 ms per price, that is roughly 1.6 hours, before any batching. The 200-step trees of [Baseline checks](hedging-results.md#baseline-checks) would cost less.

What the surrogate's error costs a hedge can still be measured once, on a small bank, if a later result needs it.

## How the pieces fit

Each idea of the pipeline is one type or one function, and training and testing share them. The diagram reads top to bottom: the settings and the inputs, the two entry points, the booking of a hedge, and the reports.

```mermaid
flowchart TB
    subgraph settings["Settings"]
        TC["HedgeTrainConfig<br/>network and optimizer fields"]
        EC["EvalConfig<br/>band grids and band target"]
        HS["HedgeSettings<br/>rebalancing, settlement, costs"]
        RM["RiskMeasure<br/>CVaR, entropic or variance, with alpha and lam"]
        TC -- holds --> HS
        TC -- holds --> RM
        EC -- holds --> HS
        EC -- holds --> RM
    end

    subgraph inputs["Inputs"]
        BANK[("HedgeDataset<br/>paths, tau, premium, surrogate Greeks")]
        NET["BandNetwork with hedge_inputs<br/>(network_hedger)"]
        BASE["no_hedge, delta_hedge, band_hedge, whalley_wilmott<br/>with bank_baseline_inputs (baseline_hedger)"]
        H["Hedger<br/>policy + the features it reads"]
        NET --> H
        BASE --> H
    end

    TRAIN["train_hedging_model<br/>Adam steps on cvar_loss or RiskMeasure.loss"]
    EVAL["evaluate_hedgers<br/>bands tuned on validation, every hedger scored on test"]
    TC -. configures .-> TRAIN
    EC -. configures .-> EVAL
    BANK --> TRAIN
    BANK --> EVAL
    H --> TRAIN
    H --> EVAL
    TRAIN -. checkpoint .-> EVAL

    HK["hedge_bank<br/>whole bank in batches, no graph"]
    HB["hedge_batch<br/>one batch, keeps the graph"]
    PNL["hedge_pnl<br/>the one P&L function"]
    OUT["HedgeOutcome<br/>pnl, costs, positions, trades"]
    LOSS["RiskMeasure.loss<br/>exact risk, lower is better"]
    TRAIN -- validation --> HK
    EVAL -- tuning and test --> HK
    TRAIN -- training steps --> HB
    HK -- each batch --> HB
    HB --> PNL
    HS -. booked at .-> PNL
    PNL --> OUT
    OUT -- pnl --> LOSS
    RM -. names .-> LOSS

    subgraph reports["Reports"]
        TR["TrainReport<br/>best network and history"]
        ER["EvalReport<br/>metrics, P&L per path, tuning scores"]
    end
    LOSS -- picks the best epoch --> TR
    OUT -- summarize, metrics and P&L per path --> ER
    LOSS -- tuning scores --> ER
```

How to read it, top to bottom:
- **Settings.** `HedgeSettings` says how a hedge is booked: rebalancing, settlement and costs. `hedge_pnl` takes it whole, so a setting is named in one place. `RiskMeasure` says how a P&L sample is judged. Both are frozen dataclasses that check their own fields.
- **A hedger.** A policy only sees an `inputs` tensor, and the network and the baselines read different features. A `Hedger` pairs a policy with the function that builds its inputs from the bank, so any hedger can be booked on any bank.
- **Booking.** `hedge_batch` hedges a list of scenarios and keeps the autograd graph, for a training step. `hedge_bank` runs `hedge_batch` over the whole bank in batches without a graph, for validation and test. Batches end on different days, so it pads each batch's positions with each path's last position, which is the position it holds after $\tau$ anyway. Both go through `hedge_pnl`, the only place the accounting lives ([One P&L function](#one-pl-function)).
- **The outcome.** `HedgeOutcome` holds each path's P&L, costs and positions. The number of trades is derived from the positions (`trades`), so it is never stored twice.
- **Judging.** `RiskMeasure.loss` is the exact risk, `-CVaR` for CVaR. Training reports it on validation after every epoch and testing tunes the bands on it, so "trained on CVaR" and "tuned on CVaR" are the same number. Only the training steps use the Rockafellar-Uryasev form `cvar_loss` ([The risk measures](#the-risk-measures)).
- **The entry points.** `train_hedging_model` steps on training batches and validates on the whole validation bank after every epoch. It saves the best network with its config. `evaluate_hedgers` loads that checkpoint, tunes the bands on a validation bank and scores every hedger on the test bank. The commands `train-hedge` and `test-hedge` call them with one flag per setting.
- **The reports.** `train_hedging_model` returns a `TrainReport` (the best network and its history), `evaluate_hedgers` an `EvalReport` (the metrics, each hedger's P&L per path, the tuning scores).

**Why the configs share pieces but stay two.** A training run and a test have fields of their own. Training has the network size, the learning rates and the epochs, and testing has the bands' grids. They agree on the two things that make a comparison fair, how a hedge is booked and how a P&L is judged. Holding the same `HedgeSettings` and `RiskMeasure` types makes those checks exist once. It also makes "the same as training, at another cost" one line: `EvalConfig(hedging=replace(train.hedging, proportional=0.001), risk=train.risk)`.

**Why two booking functions.** A training step needs the graph to backpropagate through every hedge date. Validation and test hedge thousands of paths and need no gradient, so `hedge_bank` drops the graph and the memory it holds. Both call the same `hedge_batch`, so a validation P&L is exactly what a training step would book on the same paths.

## The defaults

Each default is a flag or a dataset parameter, so an experiment can change it.

| Setting | Default | Why |
|---|---|---|
| Contract family | $T$ 3 months to 1 year, $\sigma$ 15-30%, $r$ 2-6%, $S_0/K$ 0.9-1.1, each drawn uniformly | Narrow enough to train quickly, wide enough that the surrogate is needed. Widened once training works, by generating a new dataset. $T$ is a whole number of days, so every path lives on the same daily grid and expires exactly on a grid date. |
| Rebalancing | daily | Realistic, and comparable with the earlier SAC results (also daily). The dataset is stored daily, so a coarser grid is a subset of its dates. |
| Exercise between hedge dates | the holder checks the boundary every day | The holder does not follow the hedger's schedule. On a coarser grid, the last position earns until $\tau$ and settlement happens at $\tau$. |
| Risk level | CVaR at $\alpha$ = 95% | The level used across the project so far. |
| Settlement | cash | The most common convention. Physical settlement stays available. |

**Chosen by checks.** Dataset sizes (number of contracts and paths per contract), network size and activation, batch size, $\kappa$, the learning rates and how late the late holder is are not fixed in advance. Each will be set by a check, and the check recorded here with its evidence. For example, the training set grows while the validation score still improves with more paths.
