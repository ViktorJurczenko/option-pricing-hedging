# The Deep Hedging model

Someone who sells an American put takes on a risk, and hedges it by trading the stock. Rebalancing to the option's delta every day removes most of that risk, but each trade costs money, and the costs can eat the whole premium. The model on this page is a small neural network that decides each day whether to trade and how far. It is trained by Deep Hedging (Buehler, Gonon, Teichmann and Wood, 2019). Thousands of price paths are simulated, the network hedges all of them, and gradient descent improves it on the profit and loss (P&L) it ends with.

This page explains how the model is built, one part at a time: the scenarios, the objective, the network, the gradient, and the training step. It describes the code as it is now. Two parts, the gate and the training step, also tell what went wrong before them, because that is the reason they exist. The numbers were measured 2026-11-18 to 2026-12-29 and are **not re-verified** since. The experiments behind the choices are in [hedging-rounds.md](hedging-rounds.md).

**Units.** Positions are in shares per option. Prices and P&L are in dollars per option at a strike of $K$ = 100. Trading costs have two parts: a proportional rate $\varepsilon$ on the dollars traded, and a fixed fee $f$ per trade. "The fee setting" means $\varepsilon$ = 1% plus a fee of 5 cents.

## Contents

| Section | In short |
|---|---|
| [The idea](#the-idea) | Backward induction does not fit a hedge judged on its worst paths. One network plays every path forward, and a gradient flows back. |
| [The scenarios](#the-scenarios) | Which contracts are hedged, and the simulated paths, each with its premium, its Greeks and the day the holder exercises. |
| [The objective](#the-objective) | One function books the P&L, and training lowers its conditional value at risk (CVaR), the mean loss on the worst 5% of paths. |
| [The network](#the-network) | Three outputs per day: a no-trade band around delta, and how far a trade goes. |
| [The backward pass](#the-backward-pass) | How the gradient walks back through a path, day by day, and the two places where it breaks. |
| [The gate](#the-gate) | Lets the gradient see that a trade today can save a fee later. |
| [The training step](#the-training-step) | A tail that is never empty, a good start, and a check on the gradient's norm. No run freezes any more. |
| [The defaults](#the-defaults) | Every setting, and how it was chosen. |
| [Results](#results) | The best loss tail of all the hedgers tested, at every cost. |
| [Limits](#limits) | Constant volatility and rate, one family of contracts, and simple opponents. |
| [How the pieces fit](#how-the-pieces-fit) | The code, as a diagram. |

## The idea

### Backward induction, and why it stops here

The textbook way to make a sequence of decisions is **backward induction**. Start on the last day, where the best decision is easy to find. Then step back one day. The best decision there is the one that does best today, given that tomorrow's best decision is already known. Repeat until today. The binomial tree prices the American put this way.

A hedge under trading costs does not fit this method, for two reasons:
- **The risk belongs to all paths together.** The hedger is judged on its worst 5% of paths. Whether a path is one of them depends on all the others, so a single path on a single day has no "best value" to step back from.
- **There are many situations.** The best trade depends on the price, the time left, the volatility, the rate and the shares already held. A grid with 50 values for each of these 5 numbers has over 300 million points.

### Deep Hedging: play forward, then walk back

Deep Hedging keeps the walk backward but carries something else along it. One network makes the decision on every day of every path. Training repeats three moves:
1. **Forward.** The network hedges a batch of paths from the first day to the last, and each path ends with a P&L.
2. **Score.** One number, the risk, says how bad the worst P&Ls are.
3. **Backward.** The gradient of that number is carried back from the last day to the first. It says how each decision should have been different, and the weights move a little that way.

The P&L is a known formula of the positions, so its gradient can be computed instead of estimated. No labels are needed either, since the network is trained on the very number it is judged by.

**Why not reinforcement learning.** The project's first hedger was a soft actor-critic (SAC) agent. SAC treats the P&L as a black box and estimates its gradient with a second network and random exploration. It also learns from a daily reward, which is not the risk of the final P&L. Its environment booked each hedge one day late ([B-037](../../.claude/BUGS.md#b-037-hedgingenv-applies-each-hedge-one-step-late)) and had no cash account ([B-038](../../.claude/BUGS.md#b-038-hedging-pl-has-no-cash-account-so-the-delta-baseline-hedges-the-wrong-liability)). I rebuilt the hedger rather than patch it. SAC stays available as `train-hedge-legacy` and `test-hedge-legacy`.

### The pipeline

Three commands run the project, as for the [surrogate](surrogate.md):

| Step | Command | What it does |
|---|---|---|
| 1. Dataset | `python -m optionpricing.ml.hedging.generate_hedge_dataset` | simulates a *bank* of scenarios and stores all that training does not choose |
| 2. Training | `python main.py train-hedge` | trains the network on one bank and keeps the epoch that scores best on a second |
| 3. Testing | `python main.py test-hedge` | scores the network on a third bank, next to hedges that need no network |

**Why three steps.** A bank holds only what depends on the paths. The costs, the risk measure, the rebalancing dates and the network are chosen later, so one bank serves many experiments. It also pays once for the slow part, the Greeks of every day of every path.

## The scenarios

### The contracts

Each scenario is one put contract and one daily price path. The path is a geometric Brownian motion that drifts at the contract's own rate. The strike is 100 dollars by default, and the rest is drawn uniformly from these ranges:

| Contract setting | Range |
|---|---|
| Maturity | 92 to 365 days |
| Volatility $\sigma$ | 15% to 30% |
| Rate $r$ | 2% to 6% |
| Starting price $S_0 / K$ | 0.9 to 1.1 |

**Why this family.** It is narrow enough to train quickly, and wide enough to need the surrogate. One network has to hedge all of these puts, whether they start in or out of the money.

### What a bank holds

A bank stores the path of each scenario, its premium, the day the put ends, and the delta and gamma of every day until then. The put is sold at the price of the project's neural surrogate, `PutSurrogate`, which also gives the Greeks. The experiments use three banks, with one path per contract:

| Bank | Paths | Used for | Time to generate (min, 6 cores) |
|---|---|---|---|
| Training | 50,000 | the gradient | 5.4 |
| Validation | 10,000 | choosing the epoch, tuning the baselines | 1.3 |
| Test | 20,000 | the reported scores | 2.3 |

About 46% of the training puts are exercised early. The average put lasts 192 days, so the training bank has 9.6 million days to price.

**Why the surrogate.** Pricing that many days with a tree would take over an hour:

| Pricer | Time per option | The training bank's 9.6 million days, on 6 cores |
|---|---|---|
| 1000-step tree | 3.1 to 3.2 ms | about 1.4 hours (computed from the time per option) |
| Surrogate, in batches | 6 to 9 µs | under 5.4 minutes (measured, the time of the whole generation) |

The times per option come from the [surrogate page](surrogate.md#speed). The surrogate's domain starts at one week to expiry, so the tree still prices the last week of a path. That is about 2% of the days.

### The exercise boundary

The holder of an American put chooses when to exercise, and the hedger must live with it. An optimal holder exercises the first day the price is at or below a boundary $S^{\ast}$. The boundary rises toward the strike as expiry nears. For a one-year put with $r$ = 5% and $\sigma$ = 20%, a 16,000-step tree gives (a one-off check, **not re-verified**):

| Time left | 1 year | 3 months | 1 week | 0 (expiry) |
|---|---|---|---|---|
| $S^{\ast}$ ($) | 80.94 | 86.84 | 94.57 | 100 |

**How the tree finds it.** This is where backward induction does work, because the only situation to track is the price. The tree starts at expiry, where the put is worth its payoff, and steps back one level at a time. At each node it compares two values:
- **Exercise** is worth $K - S$ now.
- **Hold** is worth the discounted average of the two nodes that can follow.

Exercising wins at low prices and holding wins at high ones, so the boundary lies between two neighbouring nodes. For the same put, on the first level of the 1000-step tree that the banks use, these are:

| Node price ($) | Hold ($) | Exercise ($) | Hold minus exercise ($) |
|---|---|---|---|
| 80.651 | 19.3440 | 19.3487 | −0.0047 |
| 81.678 | 18.3334 | 18.3220 | +0.0114 |

The code draws a straight line between the two and takes the price where "hold minus exercise" is zero (`exercise_boundary` in `optionpricing/pricing/american/batch_binomial_tree.py`). Here that is 80.95, a cent from the 80.94 of the 16,000-step tree above.

**One tree per contract is enough.** Per unit of strike, the boundary depends only on the time left, $r$ and $\sigma$. So the tree starts at the strike, whatever today's price is, and one tree gives the boundary for every day of every path. Days that fall between two levels are interpolated.

**Extra nodes at the start.** A tree starts from a single node and widens with every step. Its first levels only cover prices close to the strike, while the boundary lies well below it. There, no node is low enough for exercising to win, so there is no crossing to find. The code therefore adds $n$ nodes below every level, so that even the first one reaches the boundary.

How many are enough? The boundary is lowest when the most time is left, so it never falls below that of a put that never expires. That one has a closed form (Merton 1973):

$$
\large S^{\ast}_{\infty} = K \thinspace b, \qquad b = \frac{2r}{2r + \sigma^2}
$$

Neighbouring nodes are a factor $e^{2 \sigma \sqrt{\Delta t}}$ apart, with $\Delta t$ the length of one step. The number of extra nodes is the number of such steps from the strike down to that lowest boundary:

$$
\large n \ge \frac{\ln(1/b)}{2 \sigma \sqrt{\Delta t}}
$$

The count stays small next to the tree itself, so the extra work is modest.

**How accurate it is.** These are one-off checks, **not re-verified**, and no script was kept for them:

| Check | Result (cents) |
|---|---|
| Error of the daily boundary, 1000 steps against 8000, on 200 contracts of the family | 6 on average, 61 at most (one day before expiry) |
| What a 45-cent boundary error costs the holder, with 4 days left | about 2 |
| What a 21-cent boundary error costs the holder, for most of the option's life | about 0.1 |

The errors barely matter to the hedge, because near the boundary exercising and holding are worth almost the same. For scale, a daily delta hedge without costs already has a P&L standard deviation of 35 cents, measured on European calls ([B-038](../../.claude/BUGS.md#b-038-hedging-pl-has-no-cash-account-so-the-delta-baseline-hedges-the-wrong-liability)).

**Other holders.** The optimal holder is the default, `tree`. A bank can also have a holder who exercises late (`late`), never exercises early (`never`), or follows the Longstaff-Schwartz rule (`lsm`).

## The objective

### What a trade costs

Every rebalancing that changes the position is a trade, and every trade is paid for. Going from $\delta_{k-1}$ to $\delta_k$ shares at price $S_k$ costs

$$
\large c_k = \varepsilon \thinspace \lvert \delta_k - \delta_{k-1} \rvert \thinspace S_k + f \thinspace \mathbf{1}_{\delta_k \neq \delta_{k-1}}
$$

The first part is proportional to the dollars traded. The second is the fixed fee, due in full as soon as there is a trade, however small. Holding costs nothing. In the fee setting ($\varepsilon$ = 1%, $f$ = 5 cents), at a share price of 100 dollars:

| Trade (shares) | Proportional part (cents) | Fee (cents) | Total (cents) |
|---|---|---|---|
| 0 | 0 | 0 | 0 |
| 0.01 | 1 | 5 | 6 |
| 0.1 | 10 | 5 | 15 |
| 0.5 | 50 | 5 | 55 |

**These costs are exaggerated on purpose.** A 1% rate is excessive and unrealistic for a liquid stock, and so is a 5-cent fee on every option at every trade. I use them because they make the effect of costs easy to see: the hedger has to choose its trades carefully, and the differences between hedgers stand out.

The proportional part punishes large trades, and the fee punishes frequent ones. The two call for different hedges, which is why [the target](#the-target-where-to-trade) is learned.

### The P&L

One function, `hedge_pnl`, books every hedge in today's dollars:

$$
\large \mathrm{PL} = p_0 + \sum_{k=0}^{n} \Big[ \delta_k \big(\tilde S_{k+1} - \tilde S_k\big) - \tilde c_k \Big] - \tilde Z
$$

Each bracket is one rebalancing. It holds what the new position earns until the next one, minus what the trade cost. The sum runs from day 0, when the hedge is set up from no shares ($\delta_{-1}$ = 0), to the last rebalancing, day $n$. The formula is written for daily rebalancing, where the put ends on day $n + 1$. With fewer rebalancing dates, each position earns until the next date, or until the put ends if that comes first.

| Symbol | Meaning |
|---|---|
| $p_0$ | the premium received for the put on day 0 |
| $\delta_k$ | the shares held from day $k$ to day $k + 1$ |
| $\tilde S_k$ | the share price on day $k$, discounted to day 0 |
| $\tilde c_k$ | the cost of the trade on day $k$, discounted |
| $\tilde Z$ | the settlement, discounted: the payoff owed to the holder and the cost of closing the shares |

Discounting every price replaces a cash account, since cash that earns the rate $r$ is constant in today's dollars.

**Why one function.** The network, every baseline, training and testing all call it, so no two hedgers can be booked differently. The SAC environment kept its accounting in two places, and the copy hid the one-day lag.

### The settlement

By default the put settles in cash. If it is exercised, the hedger pays $K - S$ and closes its shares, which is one more trade with its own cost. With physical settlement (`--settlement physical`) it pays $K$, receives a share, and closes what is left. The two give the same P&L before costs. A put that expires out of the money owes the holder nothing, so the hedger only pays to close the shares it still holds.

### The risk: CVaR

Each path ends with one P&L, and training needs one number for the whole batch. I use the conditional value at risk (CVaR) at 95%, the mean P&L of the worst 5% of paths. It measures what a seller fears, how much is lost when things go badly. The variance would punish a gain as much as a loss of the same size. Other risk measures, such as the entropic risk, are available through `--risk`.

Finding the worst 5% means sorting the paths. Rockafellar and Uryasev (2000) give a form that avoids the sort. With $L = -\mathrm{PL}$ the loss of a path and $\alpha$ = 95% the level:

$$
\large \mathrm{CVaR}_{\alpha}(L) = \min_w \left( w + \frac{\mathbb{E}\big[(L - w)^{+}\big]}{1 - \alpha} \right)
$$

The best threshold $w$ is the loss that only 5% of paths exceed. It is the 95% quantile of the losses, also called the value at risk (VaR). How training sets it is explained in [No freeze](#no-freeze-the-tail-is-never-empty).

A path that loses less than $w$ contributes nothing. So the gradient is the average gradient of the tail paths, and the other 95% are ignored. This form is a loss, so training lowers it. The results report CVaR on the P&L scale, where higher is better.

**Why batches are large.** Only the tail teaches the network. A batch of 4,096 paths has about 205 of them.

## The network

The network answers one question a day: given what I see and what I hold, do I trade, and to where?

```mermaid
flowchart LR
    F["6 features of the day"] --> N["4 layers of 32 units, SiLU"]
    P["shares held"] --> N
    N --> A["a: lower width"]
    N --> B["b: upper width"]
    N --> C["c: how far a trade goes"]
    A --> BAND["no-trade band around delta"]
    B --> BAND
    BAND -- "held shares inside" --> HOLD["hold, no cost"]
    BAND -- "held shares outside" --> TRADE["trade toward delta"]
    C --> TRADE
```

### What it reads

The features are $\ln(S_k / K)$, the time left (time to maturity), $\sigma$, $r$, and the surrogate's delta $\Delta_k$ and gamma $\Gamma_k$. They are standardized with the training bank's statistics. The network also reads $\delta_{k-1}$, the shares held before the trade, because under costs the best trade depends on where the hedge already is.

**Why not the distance to the exercise boundary.** It is a function of the other inputs, and adding it changed the CVaR by at most a cent ([measured here](hedging-rounds.md#the-boundary-input-adds-at-most-a-cent)).

### The band: when to trade

The first two outputs, $a_k$ and $b_k$, set the edges of a band around delta. This is the no-transaction band network of Imaki et al. (2021):

$$
\large \mathrm{low}_k = \Delta_k - \mathrm{softplus}(a_k), \qquad \mathrm{high}_k = \Delta_k + \mathrm{softplus}(b_k)
$$

The softplus is always positive, so delta is always inside the band. If the shares held are inside too, the network does nothing. I chose this form for three reasons:
- **It holds exactly.** Inside the band the trade is exactly zero, so it is free. The SAC agent could not do that, and traded every day ([B-010](../../.claude/BUGS.md#b-010-rl-policy-under-trading-costs-keeps-trading-every-day-a-simple-band-beats-it)).
- **It starts from a sensible hedge.** Even untrained, a band around delta is a real strategy.
- **It can adapt.** The band can be wide on one day and narrow on the next, or wider on one side.

### The target: where to trade

When the shares held are outside the band, the trade first goes to the edge it crossed, $e_k$. The third output then moves it a fraction $\rho_k$ of the remaining way to delta:

$$
\large y_k = e_k + \rho_k \big(\Delta_k - e_k\big), \qquad \rho_k = 0.9 \thinspace \mathrm{sigmoid}(c_k)
$$

For example, delta is −0.40, the lower edge −0.45, and the hedger holds −0.52:

| $\rho_k$ | New position | Shares bought |
|---|---|---|
| 0 | −0.450 | 0.070 |
| 0.5 | −0.425 | 0.095 |
| 0.9 | −0.405 | 0.115 |

**Why a target.** The best place to trade to depends on the costs. When each share costs the same, the smallest trade is best, so the edge wins. A fixed fee costs the same whatever the trade's size. Once it is paid, it is better to go further toward delta, since the next trade is then further away.

**Why at most 0.9.** Moving an edge by one unit moves the target by $1 - \rho_k$. At $\rho_k$ = 1 the target would be delta itself and would teach the edges nothing. The value 0.9 is a judgment, not a measurement.

## The backward pass

This section follows the gradient from the final P&L back to the first day. PyTorch does it automatically when training calls `loss.backward()`. Writing it out shows where it can fail, and the rest of the design follows from that.

### One path, from the last day to the first

Take one path, and ask how its final P&L would change if the hedger held one more share after day $k$. Call the answer $A_k$. On the last hedge date $n$, only the last price move and the settlement are left, with $\tilde S_{\tau}$ the discounted price on the day the put ends:

$$
\large A_n = \big(\tilde S_{\tau} - \tilde S_n\big) - \frac{\partial \tilde Z}{\partial \delta_n}
$$

Each earlier day follows from the day after it:

$$
\large A_k = \big(\tilde S_{k+1} - \tilde S_k\big) - \frac{\partial \tilde c_{k+1}}{\partial \delta_k} + \frac{\partial \delta_{k+1}}{\partial \delta_k} \thinspace A_{k+1}
$$

The three terms are the three things one more share does:
1. It earns the next price move.
2. It changes the cost of tomorrow's trade.
3. It changes tomorrow's position, and through it everything after.

This has the shape of backward induction, one step back at a time from the end. What moves back is a slope, not the value of a best decision.

On each day, $A_k$ is then passed to the network's three outputs, and from there to its weights. The same weights act on every day, so their gradient is the sum over all days, averaged over the tail paths.

### The two places where it breaks

| Term | What can go wrong | The answer |
|---|---|---|
| The cost of tomorrow's trade | Whether a trade happens is a yes or no. A yes or no has no slope, so the gradient cannot see a fee that is avoided. | [The gate](#the-gate) |
| The effect on tomorrow's position | It is multiplied once per day. Over hundreds of days, a factor slightly above 1 explodes. | [A held day passes the gradient on unchanged](#a-held-day-passes-the-gradient-on-unchanged) |

## The gate

### The problem: a fee avoided is invisible

Every trade pays the fixed fee $f$ in full, whatever its size ([What a trade costs](#what-a-trade-costs)). So a wider band, or a trade that goes further toward delta, pays off later, through trades that no longer happen.

Write $d_k$ for how far the shares held are outside the band. It is positive outside and negative inside:

$$
\large d_k = \max\big(\mathrm{low}_k - \delta_{k-1}, \space \delta_{k-1} - \mathrm{high}_k\big)
$$

The decision $g_k$ is 1 (trade) when $d_k$ is positive, and 0 (hold) otherwise. This is a step. Moving an edge a little almost never flips it, so its slope is zero, and the gradient concludes that the edge has no effect on the number of trades.

**What it did to training.** Before the gate, the target was never learned under a fee ([B-046](../../.claude/BUGS.md#b-046-the-fee-trained-network-never-learns-its-target-output)). Trained networks kept $\rho$ near 0, although moving it to about 0.8 by hand lowered their validation loss by 42 to 54 cents. I compared the gradient with finite differences of the exact loss. Without a fee the two agreed. With a fee the gradient was mostly 5 to 20 times too small, and sometimes had the wrong sign ([the check](hedging-rounds.md#the-check-autograd-misses-the-fees-saved-later)).

### How it works

The gate uses two versions of the decision, one for each direction:

| Pass | Decision used | Effect |
|---|---|---|
| Forward | the exact step, 0 or 1 | positions, costs and P&L are exact |
| Backward | the slope of a smooth step, $\mathrm{sigmoid}(d_k / \eta)$ | an edge near the shares held gets a gradient |

This is called a **straight-through** estimator. The trade and its cost are both written with $g_k$:

$$
\large \delta_k = \delta_{k-1} + g_k \big(y_k - \delta_{k-1}\big)
$$

$$
\large c_k = g_k \big(\varepsilon \lvert y_k - \delta_{k-1} \rvert S_k + f\big)
$$

When $g_k$ is 0 or 1 these are exactly "hold for free" or "trade and pay". In the backward pass $g_k$ behaves like a probability of trading. Holding close to an edge now looks risky, because a trade, and its fee, is likely soon. That signal travels back through the held days to the choice that caused it (`band_trade` in `optionpricing/hedging/trades.py`).

**The gate never changes a result.** The P&L, the validation score and the test score are those of the exact rule. A badly chosen gate can only make training less effective.

### The width of the gate

The width $\eta$, in shares, says how close to an edge a position must be to feel it. This is the slope of a 5-cent fee, in dollars per share, for a position held inside the band:

| Distance to the edge (shares) | $\eta$ = 0.03 | $\eta$ = 0.1 | $\eta$ = 0.3 |
|---|---|---|---|
| 0.005 | 0.414 | 0.125 | 0.042 |
| 0.1 | 0.055 | 0.098 | 0.041 |
| 0.5 | 0.000 | 0.003 | 0.022 |

A narrow gate gives a few positions a strong push, which makes training noisy. A wide one gives a weaker push to almost all of them. The default is $\eta$ = 0.3. In the fee setting it has the best mean P&L of the widths tried, and its CVaR is 5 cents worse than at $\eta$ = 0.1 ([Round 4](hedging-rounds.md#round-4-the-network-leads-at-every-cost)).

**Does it work?** In the fee setting, 4 seeds with the gate at $\eta$ = 0.1 score a mean test CVaR of −4.655, and 4 seeds without it −4.892. The worst seed with the gate beats the best seed without it. With the gate, $\rho$ also leaves its starting value ([Round 5](hedging-rounds.md#round-5-the-start-of-rho-the-gate-and-longer-training)).

### A held day passes the gradient on unchanged

The third term of the backward step multiplies the gradient by the effect of today's position on tomorrow's, once per day. On a day without a trade, tomorrow's position *is* today's, so the factor should be exactly 1.

With a naive gate it is not. Today's position reaches tomorrow's by two extra routes:
- **Through the gate's slope.** It adds a small term to the factor, which is then multiplied over hundreds of days. In one training run the factor was 1.11 on about 200 held days, and a single path had a gradient norm of $2.4 \times 10^7$ ([B-048](../../.claude/BUGS.md#b-048)).
- **Through the network's input.** The network reads the shares held, and moves its edges in response ([B-050](../../.claude/BUGS.md#b-050)).

The code closes both routes. In these two places, and only there, it treats the shares held as a constant. The factor is then exactly 1 on a held day and 0 on a trade, whatever the network learns. Nothing can grow along a path.

**Why the cost keeps its slope.** The cost still sees the shares held. A cost is added once per day, never multiplied, so it cannot explode. It is also the route by which a fee saved later reaches an earlier choice, which is the purpose of the gate.

**Known cost.** The gradient is no longer the full one. It ignores how the network's future bands react to the shares it holds.

### The closing trade

The gate handles the fee of every rebalancing. One trade is left without it, the last one. On the day the put ends, the hedger closes the shares it still holds, whatever the band says, and pays the fee once more if it holds any.

There is no decision to smooth here, but the fee is still a step: nothing for no shares, all of it for the smallest position. The same trick gives it a slope. The forward pass charges the exact fee, and the backward pass uses the smooth function

$$
\large s(x) = 1 - e^{-\lvert x \rvert / \kappa}
$$

where $x$ is the size of the trade and $\kappa$ a width in shares. For a 5-cent fee and $\kappa$ = 0.01:

| Closing trade (shares) | Fee charged ($) | Slope of the fee ($ per share) | What it tells the network |
|---|---|---|---|
| 0.0005 | 0.05 | 4.76 | a tiny position is not worth a fee, so shrink it |
| 0.02 | 0.05 | 0.68 | shrinking it helps a bit |
| 0.2 | 0.05 | about 0 | the fee is no reason to change |

The default is $\kappa$ = 0.003, the best of five values tried ([measured here](hedging-rounds.md#under-a-fixed-fee-the-network-only-ties-the-best-band)). Those runs predate the gate, when $\kappa$ shaped the fee of every trade.

## The training step

### Why it needs care

Without a fee, training is easy. With one, it used to fail in two ways ([the probe that found the causes](hedging-rounds.md#what-froze-and-why)):
- **Freezing.** The gradient became exactly zero, and the network stopped learning for good.
- **Collapsing.** One huge gradient threw the network into trading heavily, a few epochs after its best score.

The step below prevents both.

```mermaid
flowchart TB
    START["Start: the best constant band<br/>on the training bank"]
    BATCH["Take a full batch of 4,096 paths"]
    HEDGE["Hedge them forward, through hedge_pnl"]
    W["Set w to the batch's 95% loss quantile"]
    BACK["CVaR loss, then the backward pass"]
    GUARD{"Check the<br/>gradient's norm"}
    SKIP["Skip the step"]
    CLIP["Shrink it to the cap"]
    ADAM["Adam step"]
    START --> BATCH --> HEDGE --> W --> BACK --> GUARD
    GUARD -- "infinite or NaN" --> SKIP
    GUARD -- "above the cap" --> CLIP --> ADAM
    GUARD -- "normal" --> ADAM
    ADAM --> BATCH
    SKIP --> BATCH
```

### No freeze: the tail is never empty

Only paths with a loss above the threshold $w$ send a gradient. If no path is above it, the gradient is exactly zero.

**What happened.** The threshold used to be learned, like a weight. Under a fee this froze the network in four steps ([B-043](../../.claude/BUGS.md#b-043)):
1. The losses fell by more than 10 dollars within the first epoch, and $w$ could not follow. Soon every loss was below it.
2. The gradient was then zero, but the optimizer's momentum still moved the network for a few steps, with nothing to correct it.
3. The band widened until the network no longer hedged.
4. From there the P&L did not depend on the network at all, so the gradient stayed at zero.

**What the step does.** It sets $w$ to the 95% quantile of the batch's own losses, every time. The worst 5% of the batch are then always above it, however fast the losses fall.

**Why this is the right gradient.** The quantile is the $w$ that minimizes the Rockafellar-Uryasev form. At a minimum the slope in $w$ is zero, so treating $w$ as a constant loses nothing.

**How a freeze would show.** Every epoch logs the steps with a zero gradient and the share of tail paths that never held a share. The progress bar shows a warning at the end of an epoch that had a zero-gradient step. None of the runs of rounds 4 to 6 had one.

### The start: the best constant band

The network's last layer starts with zero weights, so the untrained network uses the same band for every path and day. Its width is that of the best fixed band, found by trying a grid of widths on the training bank under the run's costs (`tuned_half_width`). On the experiments' banks that is 0.1 shares on each side in the fee setting, and 0.075 at a 1% cost.

**Why not start at the delta hedge.** That was the first design, with a half-width of 0.0067 shares. Under a fee the band then had to become many times wider before it was any good, and training froze or overshot on the way.

The target's start follows the costs. With a fee $\rho$ starts at 0.5, and without one at 0.006, almost at the edge. The start under a fee does not matter much. Five values from 0.1 to 0.85 end within 4 cents of CVaR of each other ([Round 5](hedging-rounds.md#the-start-of-rho)).

### The gradient norm check

The norm of the gradient is one number that says how large the whole step is. Before each update, the code compares it with the norms of recent steps:

| Gradient norm | What the step does |
|---|---|
| infinite or NaN | skips the update |
| above 10 times the median of the last 50 steps | shrinks the gradient to that cap, keeps its direction, then updates |
| anything else | updates as usual |

The check starts to clip once it has seen 20 steps, so that the median means something. Steps with a zero gradient are left out of it. Otherwise a run of zeros would bring the cap to zero and block every later step ([B-051](../../.claude/BUGS.md#b-051)).

**Why one spike is so harmful.** Adam divides each step by a running average of past gradient sizes. A gradient 1,000 times too large does damage twice. First it pushes every weight in one direction, which made the network trade heavily ([B-045](../../.claude/BUGS.md#b-045)). Then it stays in the average for hundreds of steps and makes all of them tiny, so the network looks frozen.

**Why a cap relative to the median.** The usual norm changes with the costs and falls during training, so a fixed cap would need tuning for each run. The factor of 10 leaves room for ordinary steps. In the [confirmation runs](hedging-rounds.md#the-confirmation-runs), an epoch's largest step stayed below 5 times its mean. The spikes that broke training were 1,000 times the usual size or more.

**It rarely acts.** The held-day rule removes the cause of the spikes, and the check is the safety net. In round 4 it clipped 12 steps over 36 runs and skipped none.

### Full batches, and the best epoch

- **Full batches only.** 50,000 paths in batches of 4,096 leave a small remainder with only 43 tail paths, and its gradient was very noisy ([B-049](../../.claude/BUGS.md#b-049)). The remainder sits the epoch out. The order is reshuffled every epoch, so different paths are left out each time.
- **The best epoch is kept.** After each epoch the network hedges the whole validation bank, and its CVaR is computed exactly. Training returns the epoch with the best score. The untrained network counts as epoch 0, so a run never returns a network that does worse on validation than the band it started from.

## The defaults

The contract ranges are listed [above](#the-contracts). The holder is the optimal one, who checks the boundary once a day.

| Training setting | Default | How it was chosen |
|---|---|---|
| Rebalancing | daily | realistic, and a coarser grid can reuse the same bank |
| Settlement | cash | the usual convention |
| Costs | none | set per run, with `--proportional` and `--fixed` |
| Risk | CVaR at 95% | $\alpha$ = 80% and 90% have a worse mean P&L at $\eta$ = 0.3 ([Round 6](hedging-rounds.md#round-6-the-gates-width-against-the-cvar-level)) |
| Network | 4 layers of 32, SiLU | the size used by Imaki et al., no larger one was tried |
| Gate width $\eta$ | 0.3 shares | best mean P&L under a fee, best CVaR at 1% ([Round 4](hedging-rounds.md#round-4-the-network-leads-at-every-cost)) |
| Fee width $\kappa$ | 0.003 shares | best of 5 values, before the gate |
| Epochs | 50 | 75 gain nothing ([Round 5](hedging-rounds.md#75-epochs-against-50)) |
| Batch size | 4,096 | about 205 paths in the tail |
| Learning rate | 0.01, constant | best of 3 values ([measured here](hedging-rounds.md#learning-rates)) |

## Results

The network with the default settings, against the best hedge without a network. That is the Whalley-Wilmott band, a formula for the band's width with one parameter, tuned on the validation bank. Under the fee it trades to delta, and otherwise to its edge, whichever suits it best.

| Cost | Hedger | CVaR 95% ($) | Mean P&L ($) | Std of P&L ($) | Costs ($) | Trades per path |
|---|---|---|---|---|---|---|
| 1% and a 5-cent fee | Whalley-Wilmott | −6.330 | −2.149 | 1.697 | 2.161 | 7.6 |
| | **Network** | **−4.701** | **−1.649** | **1.622** | **1.668** | **6.1** |
| 1% | Whalley-Wilmott | −4.613 | **−1.597** | 1.308 | **1.612** | **45.6** |
| | **Network** | **−3.655** | −1.659 | **1.086** | 1.677 | 51.6 |

CVaR and P&L: higher is better. Std, costs and trades: lower is better. The network's rows are means over 4 training seeds, whose CVaRs have a standard deviation of 0.019 (fee) and 0.004 (1%). Banks: 50,000 training, 10,000 validation and 20,000 test paths. At a 0.1% cost the network scores about −1.31 and Whalley-Wilmott −1.545. Source: [Round 4](hedging-rounds.md#round-4-the-network-leads-at-every-cost).

- **The network has the best tail at every cost.** Its worst 5% of paths lose about a quarter less than the band's under the fee, and about a fifth less at 1%.
- **Under the fee it wins on every column.** It trades less often, and pays less.
- **At 1% it pays a little more to be safer.** Its costs are about 6.5 cents higher and its P&L varies less.
- **Training is stable.** No run of rounds 4 to 6 froze. A few still have a bad stretch: with the default settings under the fee, one seed of four rose 94 cents above its best validation loss for one epoch. It came back down the next epoch, but then stayed 10 to 20 cents above its best. The best epoch is the one kept, and it scores −4.718 on the test bank, close to the mean of −4.701.

### Realistic costs

At $\varepsilon$ = 0.005% and $f$ = 0.1 cents, closer to what a liquid stock costs, the network still has the best tail. Measured 2026-12-29 with the default settings, on the same banks, with 4 training seeds. Each band trades to delta, which scored better than its edge.

| Hedger | CVaR 95% ($) | Mean P&L ($) | Std of P&L ($) | Costs ($) | Trades per path |
|---|---|---|---|---|---|
| Delta, daily | −1.195 | −0.209 | **0.414** | 0.216 | 191.5 |
| Fixed band | −1.126 | −0.120 | 0.422 | 0.125 | **101.7** |
| Whalley-Wilmott | −1.131 | −0.120 | 0.423 | 0.126 | 103.2 |
| **Network** | **−1.030** | **−0.119** | 0.465 | 0.127 | 107.3 |

The network's row is the mean over the seeds. Their CVaRs run from −1.029 to −1.031, a standard deviation of 0.13 cents. The network's lead over the fixed band is 9.7 cents of CVaR, with a standard error of 0.8 cents (paired bootstrap on the test paths). So the choice of seed matters far less than the choice of test paths. The gate width and $\kappa$ were chosen at higher costs and not tuned again here.

The full table, with every gate width and the 0.1% cost, is in [Round 4, Test results](hedging-rounds.md#test-results). The [stability of each run](hedging-rounds.md#stability) is just below it.

### Fresh paths

Some design choices, such as the gate and its width, were compared on the test bank. That could favour the network on those very paths. So I scored the four shipped networks on two new test banks of 20,000 paths, drawn after every choice was made. The lead is how much smaller the network's CVaR loss is than that of the better band on the same bank.

| Cost | Lead, test bank (seed 3) | Lead, fresh bank (seed 101) | Lead, fresh bank (seed 102) |
|---|---|---|---|
| 0.005% and a 0.1-cent fee | 8.7% | 7.8% | 8.4% |
| 0.1% | 14.9% | 14.3% | 14.0% |
| 1% | 20.6% | 20.9% | 20.7% |
| 1% and a 5-cent fee | 25.7% | 25.4% | 26.7% |

Measured 2026-12-29 with training seed 1 of each cost. The bands keep the values tuned on the validation bank.

**The lead is not an artefact of the test bank.** It moves by at most about one percentage point, in both directions. The fresh banks come from the same simulator, with a constant volatility and rate, so this says nothing about a market that behaves differently.

## Limits

- **One parameter against a network.** The bands have one parameter for the whole family, while the network adapts to each contract. A band tuned per group of contracts would be a stronger opponent, and has not been tried.
- **Volatility and rate are constant.** Prices follow a geometric Brownian motion. Each contract has its own volatility and rate, but they stay the same along its whole path, and the hedger knows them. In a real market both move. The stock alone cannot hedge a change in volatility, so real losses could be larger than here.
- **One family.** The network only saw puts sold with three months to a year left. Nothing here says how it does outside of that.
- **The gradient is approximate.** The gate and the closing fee use smooth slopes, and the held shares are treated as constants. The scores are exact, but another gradient might train a better network.

## How the pieces fit

Training and testing share the same types and functions. The diagram reads top to bottom: the settings and inputs, the two entry points, the booking of a hedge, and the reports.

```mermaid
flowchart TB
    subgraph settings["Settings"]
        TC["HedgeTrainConfig<br/>network and optimizer fields"]
        EC["EvalConfig<br/>band grids and band target"]
        HS["HedgeSettings<br/>rebalancing, settlement, costs"]
        RM["RiskMeasure<br/>CVaR, entropic or variance"]
        TC -- holds --> HS
        TC -- holds --> RM
        EC -- holds --> HS
        EC -- holds --> RM
    end

    subgraph inputs["Inputs"]
        BANK[("HedgeDataset<br/>paths, tau, premium, surrogate Greeks")]
        NET["BandNetwork"]
        BASE["no_hedge, delta_hedge,<br/>band_hedge, whalley_wilmott"]
        H["Hedger<br/>a policy and the features it reads"]
        NET --> H
        BASE --> H
    end

    TRAIN["train_hedging_model"]
    EVAL["evaluate_hedgers"]
    TC -. configures .-> TRAIN
    EC -. configures .-> EVAL
    BANK --> TRAIN
    BANK --> EVAL
    H --> TRAIN
    H --> EVAL
    TRAIN -. checkpoint .-> EVAL

    HK["hedge_bank<br/>whole bank, no gradient"]
    HB["hedge_batch<br/>one batch, keeps the gradient"]
    PNL["hedge_pnl<br/>the one P&L function"]
    OUT["HedgeOutcome<br/>P&L, costs, positions"]
    LOSS["RiskMeasure.loss<br/>exact risk, lower is better"]
    TRAIN -- validation --> HK
    EVAL -- tuning and test --> HK
    TRAIN -- training steps --> HB
    HK -- each batch --> HB
    HB --> PNL
    HS -. booked at .-> PNL
    PNL --> OUT
    OUT --> LOSS
    RM -. names .-> LOSS

    subgraph reports["Reports"]
        TR["TrainReport<br/>best network and history"]
        ER["EvalReport<br/>metrics and P&L per path"]
    end
    LOSS -- picks the best epoch --> TR
    LOSS -- tuning scores --> ER
    OUT -- metrics --> ER
```

- **A `Hedger` pairs a policy with the features it reads.** The network and the baselines read different features, and this lets any of them run on any bank.
- **Everything is booked by `hedge_pnl`.** `hedge_batch` keeps the graph for a training step. `hedge_bank` runs it over a whole bank without one, which saves memory.
- **Training and testing share `HedgeSettings` and `RiskMeasure`.** The bands are tuned on the risk the network was trained on, at the same costs. By default `test-hedge` reads both from the checkpoint.
- **Every hedger built on delta uses the surrogate's delta.** So the network differs from a baseline only by what it learned, not by its pricing model.

The files are listed in [architecture.md](../architecture.md).

## Reproducing the runs

From the project root. A run with its test takes about 14 minutes on a 6-core CPU.

```
D=artifacts/runs/hedging/2026-11-18_round1/data/tree
python -m optionpricing.ml.hedging.generate_hedge_dataset --split train --n_contracts 50000 --output_dir $D   # ~5.4 min
python -m optionpricing.ml.hedging.generate_hedge_dataset --split val   --n_contracts 10000 --output_dir $D   # ~1.3 min
python -m optionpricing.ml.hedging.generate_hedge_dataset --split test  --n_contracts 20000 --output_dir $D   # ~2.3 min

# train under the fee, then test. Drop --fixed for the 1% cost
python main.py train-hedge --train_path $D/hedge_train.npz --valid_path $D/hedge_val.npz --checkpoint_path <ckpt> --proportional 0.01 --fixed 0.05 --seed 1
python main.py test-hedge  --test_path $D/hedge_test.npz --valid_path $D/hedge_val.npz --checkpoint_path <ckpt> --band_widths 0 0.0125 0.025 0.05 0.075 0.1 0.125 0.15 0.175 0.2 0.225 0.25 0.3 0.35 0.4 --risk_aversions 0.005 0.01 0.02 0.03 0.05 0.07 0.1 0.15 0.2 0.3 0.5 1.0 2.0 5.0 10.0 20.0 50.0
```

For the [realistic costs](#realistic-costs), use `--proportional 0.00005 --fixed 0.001` for both commands, and narrower bands in the test: `--band_widths 0 0.0025 0.005 0.0075 0.01 0.0125 0.015 0.02 0.025 0.03 0.04 0.05 0.075 0.1 --risk_aversions 0.1 0.3 0.5 1.0 2.0 5.0 10.0 20.0 50.0`. The run of 2026-12-29 used longer grids. These shorter ones hold the same best bands and give the same scores.

At the 1% cost, test without the `--band_widths` and `--risk_aversions` flags. The default grids hold the best band there.

For the [fresh paths](#fresh-paths), generate a bank with another seed, then pass it to `test-hedge` as `--test_path`, with a shipped network and the band grids of its cost. At 0.1%, the grids of the fee command need the half-width 0.015 added. The commands below are for the 1% cost.

```
F=artifacts/data/fresh101
python -m optionpricing.ml.hedging.generate_hedge_dataset --split test --n_contracts 20000 --seed 101 --output_dir $F   # ~2.3 min
python main.py test-hedge --test_path $F/hedge_test.npz --valid_path $D/hedge_val.npz --checkpoint_path artifacts/checkpoints/hedge_network_cost1pct.pth
```
