# The Deep Hedging model

This page explains the Deep Hedging model built in this project: what it does, how it is built, and the choices I made along the way, each with its motivation. The measured results, from the checks that pin each part to the evaluations of the hedgers, are on their own page, [hedging-results.md](hedging-results.md).

**What it does.** The model hedges a short American put. The hedger sells the put at the price given by the project's neural surrogate (`PutSurrogate`), then trades the stock once a day until the holder exercises or the put expires. A neural network chooses the stock position on each day. It does not output the position directly. It outputs a no-trade band around the surrogate's delta (Imaki et al. 2021), so it starts as the delta hedge and learns when a trade is not worth its cost. The aim is a hedge that stays safe when trading costs money, where rebalancing to delta every day spends most of the premium.

**How it learns.** The network is trained by Deep Hedging (Buehler, Gonon, Teichmann and Wood, 2019). Thousands of price paths are simulated, and one differentiable function books the hedge's final profit and loss (P&L) on each. Gradient descent then lowers a risk measure of those P&Ls, by default the conditional value at risk (CVaR) at 95%, the mean loss on the worst 5% of paths. The P&L is a known formula of the positions, so its gradient is exact, and the network is trained on the very number it is judged by.

**How it is built.** The pipeline has three steps, each run by its own command. `python -m optionpricing.ml.hedging.generate_hedge_dataset` simulates a bank of scenarios: paths, contracts, premiums, the surrogate's Greeks and the day each holder exercises. `python main.py train-hedge` trains the network on one bank and keeps its best epoch on another. `python main.py test-hedge` scores it on a third bank, next to analytic baselines (no hedge, delta, a fixed band and the Whalley-Wilmott band).

**Where it comes from.** The project's first hedger was a reinforcement-learning agent, Soft Actor-Critic (SAC). Its environment booked each hedge one day late ([B-037](../../.claude/BUGS.md#b-037-hedgingenv-applies-each-hedge-one-step-late)) and had no cash account ([B-038](../../.claude/BUGS.md#b-038-hedging-pl-has-no-cash-account-so-the-delta-baseline-hedges-the-wrong-liability)). Its exercise dates came from a rule fitted on the same paths it was tested on. Rather than patch it, I rebuilt the hedger on a correct P&L. SAC is kept as `train-hedge-legacy` and `test-hedge-legacy` for one later comparison.

**Status.** Everything on this page is built and runs through the commands above. The network is trained and scored on the full banks, and [hedging-results.md](hedging-results.md) holds the results. The fixed-fee sweep, a retrain with a faster CVaR threshold and a redesign for the fee ([The redesign under a fixed fee](#the-redesign-under-a-fixed-fee)) have run. Training under a fee is not stable yet ([B-045](../../.claude/BUGS.md#b-045-fee-trained-hedging-networks-collapse-once-the-cvar-threshold-reaches-its-level)), and the redesign's target output stays near its starting value. The work is planned in [`.claude/PLAN.md`, Hedging rebuild](../../.claude/PLAN.md#hedging-rebuild).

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

On day $k$ the network sees seven features: $\ln(S_k/K)$, the time left $T - t_k$, $\sigma$, $r$, the surrogate's $\Delta_k$ and $\Gamma_k$, and its own previous position $\delta_{k-1}$. An optional 8th input, the distance to the exercise boundary $\ln\big(S_k / S^{\ast}(T - t_k)\big)$, is switched on by a flag.

All of them except $\delta_{k-1}$ depend only on the path, so they are computed once, when the dataset is generated. $\delta_{k-1}$ is needed because under costs the best trade depends on the position already held. The boundary input is optional so that an experiment can train with and without it, against an optimal holder and a late one, and measure whether the network learns from it.

## The exercise boundary

The holder exercises the first time $S_t \le S^{\ast}(t)$, with the boundary $S^{\ast}$ read from the binomial tree (`exercise_boundary` in `optionpricing/pricing/american/batch_binomial_tree.py`). The holder checks once a day, day 0 included. A put not exercised early ends at expiry, and settlement pays it only if it is in the money.

How the exercise date $\tau$ is found stays a choice per dataset, so suboptimal holders can be tested too:

| Method | The holder exercises |
|---|---|
| `tree` | at the tree's boundary, optimally |
| `lsm` | by Longstaff-Schwartz's rule, to compare with the legacy results |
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

The gradient is biased. It is the slope of $s$, not of the true expected fee. Its direction is right, since a smaller trade is closer to no trade, but its size depends on $\kappa$. A small $\kappa$ gives strong signals only for very small trades, and a large one pushes on bigger trades too. So $\kappa$ is a training setting, tried over a few values. Of 0.001 to 0.1 shares, 0.003 trains best ([hedging-results.md, Under a fixed fee the network only ties the best band](hedging-results.md#under-a-fixed-fee-the-network-only-ties-the-best-band)).

The fee widens the band through trading days only. On a day the network trades, the clamp puts $\delta_k$ on a band edge, and "shrink $x_k$" moves that edge toward yesterday's position, which widens the band. Once the trade is exactly 0, the fee and its gradient disappear. Holding days give no fee gradient, which is fine, because no fee was paid.

The reported numbers stay honest. The P&L, the loss value, validation checkpointing and testing all charge the exact fee. A poor $\kappa$ can make training less effective, but it can't make the results look better than they are.

## The redesign under a fixed fee

Under a fixed fee the round 2 networks had two weaknesses ([hedging-results.md, Under a fixed fee the network only ties the best band](hedging-results.md#under-a-fixed-fee-the-network-only-ties-the-best-band)). Their training collapsed once the CVaR threshold $w$ reached its level ([B-045](../../.claude/BUGS.md#b-045-fee-trained-hedging-networks-collapse-once-the-cvar-threshold-reaches-its-level)). And the clamp can only move a position to the band's edge, while the best analytic bands under a fee trade back to delta ([B-044](../../.claude/BUGS.md#b-044-fee-runs-scored-the-network-against-bands-that-trade-to-their-edge-only)). I added one change to the network and two to the training to address them.

| Change | What it does | Flag |
|---|---|---|
| Learned target | A third output $c_k$ moves a position that leaves the band past the edge $e_k$, a fraction $\rho_k = 0.9 \mathrm{sigmoid}(c_k)$ of the way to delta. $\rho$ starts at 0.006, so the untrained network trades to the edge. | `--learn_target` |
| Decaying rates | Each Adam rate falls by a cosine over the run, to the fraction given of its start. | `--lr_decay`, `--w_lr_decay` |
| Clipping | The norm of the network's gradient is capped at every step. | `--grad_clip` |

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

**Source.** `artifacts/runs/exp_round3/report/*.json`, the training histories in `artifacts/runs/exp_round3/hist/` and the status lines of `artifacts/runs/exp_round3/status.txt`. The SEs and the values of $\rho$ are in `artifacts/runs/exp_round3/analysis/bootstrap_rho.txt` (about 10 min), and the probe below in `artifacts/runs/exp_round3/analysis/rho_probe.txt` (about 5 min). Both scripts sit next to their outputs and run from the project root.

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

`artifacts/runs/exp_round3/analysis/rho_gradcheck.py` (about 15 min, output in `artifacts/runs/exp_round3/analysis/rho_gradcheck.txt`) takes round 3 networks and compares three slopes of the training loss `cvar_loss(pnl, w)` in the target logit's bias, on the 10,000 validation paths with the network's trained `w`:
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

On a held date $\partial \delta_{k+1} / \partial \delta_k$ = 1 (up to the gate's own small term), so the signal crosses the held dates intact. The band's edges get the same signal, through $d$: a wider band means fewer crossings. The proportional cost goes through the gate too, so the gradient sees both costs a skipped trade saves, not only the fee. Under the gate the fee's gradient no longer uses $\kappa$ on trades. $\kappa$ still shapes the closing trade at settlement.

Pinned by `tests/unit/test_pnl.py::test_the_gate_lets_a_fee_three_dates_ahead_reach_the_choice_that_risks_it`. A flat path, a band whose centre drifts up, and a position held for three dates that sits 0.005 shares inside the edge on day 3. Without the gate the slope of the costs in $\rho_0$ is 0. With it, the slope matches the closed form $f \thinspace \mathrm{sigmoid}'(d_3/\eta)/\eta \cdot 0.1$, plus the small terms of the held days.

### Where it lives

| Piece | Where | What |
|---|---|---|
| `band_trade(position, lower, upper, target, gate_width)` | `optionpricing/hedging/trades.py` | The one rule by which a band holds or trades. Returns a `Trade(position, planned, indicator)`. The network and the band baselines (`band_hedge`, `whalley_wilmott`) all call it. |
| `hedge_pnl` | `optionpricing/hedging/pnl.py` | A policy may return a `Trade`. The cost is then `transaction_cost(planned, S, ..., indicator=indicator)` = `indicator * (ε |planned| S + f)`. A bare position keeps the old path (`no_hedge`, `delta_hedge`, the baselines, a network without a gate). |
| `BandNetwork(..., rho_max, init_rho, gate_width)` | `optionpricing/ml/hedging/hedge_model.py` | `rho_max` the cap on $\rho$, in (0, 1], default 0.9. `init_rho` the starting $\rho$, default None (the old start, 0.006). `gate_width` = $\eta$, default None (no gate, returns a bare position). The width is a training setting and is not saved, so a loaded network has no gate. Old checkpoints load unchanged. |
| `HedgeTrainConfig.gate_width`, `gate_decay`, `rho_max`, `init_rho` | `optionpricing/ml/hedging/hedge_training.py` | $\eta$ decays by a cosine to `gate_decay` of its start, like the rates. The width is logged per epoch (`gate_width` in the history). |
| `--gate_width`, `--gate_decay`, `--rho_max`, `--init_rho` | `python main.py train-hedge` | The same, as flags. |

**Why $\rho$ can now start at 0.5 and be capped at 1.** The cap at 0.9 was there because without a gate the edges learned only through the target, scaled by $1 - \rho$. With the gate they also learn through how often the band is crossed. Starting at 0.5 lets training move $\rho$ either way, so its direction checks the gradient: up under the fee, down under 1% alone.

**$\eta$ is a bias-variance knob,** like $\kappa$. A small $\eta$ gives a gradient only to positions very near an edge, a large one to positions far inside too. It is chosen by a check (round 4 tries 3 values).

### Short check: does $\rho$ move the right way

`artifacts/runs/gate_check/gate_check.py` (about 10 min, output in `artifacts/runs/gate_check/gate_check.txt`, histories in `artifacts/runs/gate_check/*.json`). Seed 1, 10 epochs on the round 3 banks, round 3's schedule (`lr` 1e-2 to 1e-3, `w_lr` 1e-1 to 1e-2), `--learn_target --init_rho 0.5`, $\eta$ = 0.01 where gated. Fee is 1% plus <span>$</span>0.05 at $\kappa$ = 0.003. $\rho$ is measured on the validation trades of the best network.

| Run | Validation CVaR loss, untrained ($) | Best ($), epoch | $\rho$ on trades, mean | Trades per path |
|---|--:|---|--:|--:|
| Fee, with the gate | 22.67 | 13.55, epoch 1, then frozen at 15.27 | 0.21 | 19.5 |
| Fee, no gate | 22.67 | 8.28, epoch 10, still falling | 0.06 | 34.0 |
| 1% only, with the gate | 9.53 | 3.84, epoch 10 | 0.07 | 41.0 |

- 1% only: $\rho$ falls from 0.5 to 0.07, as it should.
- Fee without the gate: $\rho$ falls to 0.06. The old fee gradient pushes $\rho$ down, as the check above predicts.
- Fee with the gate: from epoch 2 on the run sits at 15.27, the no-hedge level, the zero-gradient freeze of [B-043](../../.claude/BUGS.md#b-043-fee-trained-hedging-networks-freeze-with-zero-gradient). So it says nothing yet about $\rho$. Not yet explained. The start at $\rho$ = 0.5 with the untrained tiny band trades almost daily, so the untrained loss (22.67) and the first $w$ are high, as in B-043. A large first gate gradient is a second suspect. One seed only.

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

and that the minimizing $w$ is the VaR. So training lowers this expression over the network and $w$ together, with no sort. $w$ is one extra trainable number with its own learning rate. In earlier experiments outside this repository (not re-run here), $w$ on the network's learning rate lagged far behind the true VaR, and the network did no better than delta. The training loop takes the two learning rates separately, so an experiment can check this. $w$ starts at the VaR of the untrained network's loss on the first training batch, so it begins near its optimum.

**A fractional tail counts the edge path for its share.** With $n$ paths the tail holds $(1 - \alpha) n$ of them, which is often not a whole number. Rounding up to a whole number of paths, as the legacy metric did, makes the reported CVaR differ from the minimum of the training form by up to one path's share. Counting the edge path for the fraction inside the tail makes the two equal at every batch size. When the tail is a whole number of paths, as with 2,000 paths at 95%, both definitions give the plain average of the worst ones.

**The entropic risk is the alternative.** It uses every path, so its gradient is less noisy than CVaR's, which comes from about 5% of the batch. But it has no reading as plain as "the average of the worst 5%", so it is not the reported metric. $e^{-\lambda \mathrm{PL}}$ overflows on a large loss, so the mean is taken in log space (`logsumexp`).

**The variance is a reference.** It is the quadratic hedging criterion of the textbooks, and its square root is what the earlier results called the hedging error. It is not the default because it penalizes gains.

## The pipeline

The pipeline has three steps, as for the tree surrogate:
1. **Dataset** (`generate_hedge_dataset.py`) simulates the paths, draws one contract per path, and computes the premium (the surrogate's price at $t_0$), the surrogate's delta and gamma per day, the boundary and $\tau$. It saves them with the metadata that produced them (seeds, ranges, surrogate checkpoint, exercise method).
2. **Training** (`hedge_training.py`, run as `python main.py train-hedge`) trains the band network on a dataset.
3. **Testing** (`hedge_evaluation.py`, run as `python main.py test-hedge`) scores the network and every baseline (no hedge, surrogate delta, a fixed band, the Whalley-Wilmott band) on a test dataset with its own seed.

Every hedger is tested on the same paths, so their differences come from the hedging and not from the draw of paths. The two bands are tuned on a validation dataset, on the risk measure the network is trained on and at the costs they are tested at, so each is the best of its family for that test. `test-hedge` reads the costs and the risk measure from the network's checkpoint. By default the test therefore runs at the training settings, and a flag changes one of them.

| Fixed when the dataset is generated | Chosen at train or test time |
|---|---|
| Paths (daily), contracts, premiums | Rebalancing frequency (weekly dates are a subset of the daily ones) |
| Surrogate delta and gamma per day | Cost rates $\varepsilon$ and $f$, and $\kappa$ |
| Boundary and $\tau$, from the chosen method | Settlement, risk measure, $\alpha$ or $\lambda$ |
| Metadata | Network size, learning rates, the boundary input |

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
- **Settings.** `HedgeSettings` says how a hedge is booked: rebalancing, settlement and costs. Its fields are the keyword names of `hedge_pnl`, so it is passed as `**asdict(settings)`. `RiskMeasure` says how a P&L sample is judged. Both are frozen dataclasses that check their own fields.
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
