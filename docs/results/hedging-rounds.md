# Deep Hedging: the experiment log

This page lists the experiments behind the Deep Hedging network, in the order they were run: what each one asked, its numbers, and what it decided. [hedging-training.md](hedging-training.md) explains the parts themselves, so they are not explained again here.

Each section describes the code of its time, and some settings named here no longer exist. The numbers were measured 2026-11-17 to 2026-12-21 and are **not re-verified** since. The longer notes, with every table, are in the git history: `docs/results/hedging-training.md` and `docs/results/hedging-results.md` at commit `ccca9e0`.

**Units.** Prices, P&L and risks are in dollars per option at $K$ = 100. Positions are in shares. The score is the conditional value at risk (CVaR) at 95%, the mean P&L of the worst 5% of paths, so higher is better. A CVaR *loss* is its opposite, so lower is better.

**The fee setting** is a 1% proportional cost plus 5 cents per trade.

**The lead** is the network's test CVaR minus that of the Whalley-Wilmott band, the best hedge without a network. A positive lead means the network has the better tail. "SE" is a standard error from a paired bootstrap of the test paths.

## Contents

| Section | What it decided |
|---|---|
| [First checks](#first-checks) | The P&L is fair and the training loop learns. Whalley-Wilmott is the hedge to beat. |
| [Rounds 1 and 2: proportional costs work, the fee does not](#rounds-1-and-2-proportional-costs-work-the-fee-does-not) | The network wins under proportional costs. Under a fee it only ties the best band. |
| [Round 3: neither change works yet](#round-3-neither-change-works-yet) | A learned target and gradient clipping do not fix the fee. |
| [The gate on the trade decision](#the-gate-on-the-trade-decision) | The gradient misses the fees saved later. The gate is the fix. |
| [Stable training under a fee](#stable-training-under-a-fee) | Five causes of freezes and collapses, each with its fix. |
| [Round 4: the network leads at every cost](#round-4-the-network-leads-at-every-cost) | The final network, over 4 seeds, 3 costs and 3 gate widths. |
| [Round 5: the start of $\rho$, the gate and longer training](#round-5-the-start-of-rho-the-gate-and-longer-training) | The gate beats no gate. 50 epochs are enough. |
| [Round 6: the gate's width against the CVaR level](#round-6-the-gates-width-against-the-cvar-level) | A gate width of 0.3 trained at CVaR 95% becomes the default. |
| [Sources](#sources) | Where each round's files are. |

## First checks

### Baseline checks

On a small bank of 4 short contracts with 500 paths each, every hedge should make about 0 on average when trading is free. It does:

| Hedge, no costs | Mean P&L ($) | Standard error ($) | Std of P&L ($) |
|---|---|---|---|
| No hedge | −0.087 | 0.111 | 4.96 |
| Delta, daily | +0.006 | 0.009 | 0.40 |
| Delta, every 4 days | −0.003 | 0.018 | 0.79 |

At a 1% cost, both bands gain about 2 dollars of CVaR over the daily delta hedge, and roughly halve its costs:

| Hedge, 1% cost | Costs ($) | CVaR 95% ($) |
|---|---|---|
| Delta, daily | 3.23 | −5.74 |
| Whalley-Wilmott, risk aversion 1 per dollar | 1.57 | −3.78 |
| Fixed band, half-width 0.1 shares | 1.75 | −3.70 |

The SE of each gain is 0.09 to 0.11. `tests/integration/test_baselines_vs_tree.py` asserts the same properties.

### Training checks

- **The loop learns.** On 1,000 short European puts at a 1% cost, 15 epochs take the validation CVaR loss from 4.20 to 3.04, and the costs from 1.94 to 1.22 dollars. The best epoch is the 13th (`tests/integration/test_hedge_training_learns.py`).
- **A small learning rate barely opens the band.** On 4,000 contracts, a rate of 1e-3 takes the loss from 8.48 to 8.25 in 8 epochs of 4 steps. A rate of 1e-2 takes it to 4.90 in 4 epochs.

### First evaluation

The baselines on the full test bank of 20,000 paths at a 1% cost, with each band tuned on 10,000 validation paths:

| Hedger | Tuned value | Costs ($) | Trades per path | Std of P&L ($) | CVaR 95% ($) |
|---|---|---|---|---|---|
| No hedge | | 0 | 0 | 7.29 | −15.26 |
| Delta, daily | | 5.14 | 191 | 2.32 | −10.42 |
| Fixed band | half-width 0.075 shares | 1.83 | 52 | 1.28 | −4.73 |
| **Whalley-Wilmott** | risk aversion 1.4 per dollar | **1.61** | **46** | 1.31 | **−4.61** |

- **The bands more than halve the delta hedge's tail loss**, because they trade four times less.
- **Whalley-Wilmott is the best baseline.** Its width follows the put's gamma, so one parameter fits the whole family better than a fixed width.
- **The tuning grids matter.** A first, coarser grid stepped over the best fixed band. The finer grids are now the defaults.

## Rounds 1 and 2: proportional costs work, the fee does not

These networks could only trade to the band's edge. They had no gate, and learned the CVaR threshold $w$ like a weight. Both rounds use the banks of [hedging-training.md](hedging-training.md#what-a-bank-holds), with 4 seeds unless stated.

### Learning rates

At a 1% cost, one seed, 50 epochs:

| Learning rate | Best validation CVaR loss ($) |
|---|---|
| 1e-3 | 3.784 |
| 3e-3 | 3.656 |
| **1e-2** | **3.638** |

### The network beats the bands under proportional costs

| Cost | Whalley-Wilmott, CVaR 95% ($) | Network, CVaR 95% ($) | Lead ± SE ($) |
|---|---|---|---|
| 1% | −4.613 | −3.658 | +0.95 ± 0.03 |
| 0.1% | −1.545 | −1.314 | +0.23 ± 0.01 |

At 1% the lead comes with a narrower spread of outcomes, not with cheaper trading. In [round 4](#test-results), the standard deviation of the network's P&L is 1.09, against 1.31 for Whalley-Wilmott, and its costs are slightly higher. At 0.1% neither explains the lead: the network's spread is slightly wider, 0.52 against 0.50, and the costs are about equal.

### The boundary input adds at most a cent

The network could also read the distance to the exercise boundary. With it the test CVaR is −3.663, and without it −3.668, less than the spread between seeds. The boundary depends only on inputs the network already has, so the option was removed.

### A late holder changes little for a hedger

Here the holder waits until the price is 5% below the boundary before exercising. The unhedged seller's CVaR drops by 2.25. The network's drops by only 0.18, from −3.67 to −3.85, and it keeps its lead over the bands.

### Under a fixed fee the network only ties the best band

The parameter $\kappa$ shapes the fee's gradient. Each value has 4 seeds of 100 epochs. The best band here is Whalley-Wilmott trading to delta, at −6.330.

| $\kappa$ (shares) | Test CVaR 95% ($) | Lead ($) |
|---|---|---|
| 0.001 | −8.374 | −2.04 |
| **0.003** | **−6.223** | **+0.11** |
| 0.01 | −6.581 | −0.25 |
| 0.03 | −6.699 | −0.37 |
| 0.1 | −6.692 | −0.36 |

- **$\kappa$ = 0.003 trains best**, and is still the default.
- **Training is the weak point.** 11 of the 20 runs froze at the level of no hedge for 22 epochs or more. With a threshold that learns ten times faster, every run reached its best score by epoch 32 and then collapsed into heavy trading.
- **The network can do better.** One of those seeds led by 0.62 before it collapsed.

## Round 3: neither change works yet

Round 3 added the learned target $\rho$, a decaying learning rate and a fixed cap on the gradient. 4 seeds of 80 epochs each:

| Arm | Test CVaR 95% ($) | Lead, mean of seeds ($) | Worst rise above the best validation loss ($) |
|---|---|---|---|
| Fee, target and decay | −6.110 | +0.22 | 6.4 to 16.8 |
| **Fee, target, decay and cap** | **−5.948** | **+0.38** | 5.4 to 6.5 |
| 1%, target and decay | −3.655 | +0.96 | 0.12 to 0.26 |

- **Every fee run still collapses.** The cap helps a run recover, but does not prevent the collapse.
- **The target is not learned.** Under the fee $\rho$ stays below 0.017. Yet moving it to about 0.8 by hand, without retraining, lowers the validation loss by 0.42 to 0.54.

## The gate on the trade decision

### The check: autograd misses the fees saved later

I compared the gradient in $\rho$ with finite differences of the exact loss, on the round 3 networks. Slopes are in units of 10⁻³, and a negative one means a larger $\rho$ helps:

| Trained network | Slope from autograd | Slope from finite differences |
|---|---|---|
| Fee, target and decay | +1.35 | −3.7 to −5.5 |
| Fee, target, decay and cap | −0.11 | −1.2 to −4.4 |
| Fee, target only | −0.24 | −2.4 to −4.9 |

Under the fee the gradient is far too small, or has the wrong sign. At $\rho$ = 0.5 on the 1% network, the two agree (+221 against +179 to +234). So the fee is what breaks the gradient, through the yes-or-no decision to trade ([B-046](../../.claude/BUGS.md#b-046-the-fee-trained-network-never-learns-its-target-output)). [The gate](hedging-training.md#the-gate) gives that decision a slope.

## Stable training under a fee

### What froze, and why

The first run with the gate froze. A probe that logs every training step, instead of every epoch, found five causes:

| Cause | What the probe showed | Fix |
|---|---|---|
| The learned threshold cannot follow the loss, so the tail is empty ([B-043](../../.claude/BUGS.md#b-043)) | from step 9 on, no path is above $w$ | $w$ is the batch's 95% quantile |
| The network starts 30 times too narrow | it has to widen its band from 0.0067 to about 0.2 shares, with large gradients on the way | start at the best constant band |
| The gate's gradient compounds over held days ([B-048](../../.claude/BUGS.md#b-048), [B-050](../../.claude/BUGS.md#b-050)) | gradient norms of 10⁷ to 10¹⁷ | a held day passes the gradient on unchanged |
| The last batch of an epoch is small ([B-049](../../.claude/BUGS.md#b-049)) | norms up to 355, against about 10 for a full batch | full batches only |
| One spike throws the network off ([B-045](../../.claude/BUGS.md#b-045)) | a norm of 9,650, then the validation loss goes from 5.14 to 16.93. Round 3's spikes reached 10¹⁶ | the gradient norm check |

The fixes replaced six settings, among them the learning rate's decay and the fixed cap.

### The confirmation runs

One seed, 40 epochs, with all five fixes:

| Run | Test CVaR 95% ($) | Lead ± SE ($) | Trades per path | Stable |
|---|---|---|---|---|
| **Fee, gate width 0.1** | **−4.688** | **+1.64 ± 0.05** | 7.9 | yes |
| Fee, gate width 0.01 | −5.657 | +0.67 ± 0.04 | 18.5 | no, noisy to the end |
| Fee, no gate | −4.904 | +1.43 ± 0.05 | 9.3 | yes |
| 1% | −3.666 | +0.95 ± 0.03 | 47.4 | yes |

- **The fee is solved.** No run froze or collapsed, and the lead went from +0.38 in round 3 to +1.64.
- **The norm check was loosened.** An epoch's largest gradient norm reached 4.6 times its mean, so the first cap, at 5 times the median, caught ordinary steps. It is now 10. A cap above about 30 would come too late, since a step that large slows Adam down for hundreds of steps.

## Round 4: the network leads at every cost

Round 4 trains the final design over 4 seeds, 3 costs and 3 gate widths $\eta$, 36 runs of 50 epochs. **The default network is the one at $\eta$ = 0.3.**

### Test results

The network's rows are means over the 4 seeds. The seed sd is the standard deviation of their CVaRs.

| Cost | Hedger | CVaR 95% ($) | Seed sd ($) | Mean P&L ($) | Std of P&L ($) | Costs ($) | Trades per path |
|---|---|---|---|---|---|---|---|
| Fee | Whalley-Wilmott, to delta | −6.330 | | −2.149 | 1.697 | 2.161 | 7.6 |
| | Network, $\eta$ = 0.03 | −4.981 | 0.068 | −2.249 | 1.307 | 2.270 | 12.5 |
| | Network, $\eta$ = 0.1 | **−4.655** | 0.017 | −1.898 | 1.467 | 1.918 | 9.3 |
| | **Network, $\eta$ = 0.3** | −4.701 | 0.019 | **−1.649** | 1.622 | **1.668** | **6.1** |
| 1% | Whalley-Wilmott, to its edge | −4.613 | | **−1.597** | 1.308 | **1.612** | **45.6** |
| | Network, $\eta$ = 0.03 | −3.679 | 0.005 | −1.739 | **1.029** | 1.756 | 49.0 |
| | Network, $\eta$ = 0.1 | −3.666 | 0.008 | −1.705 | 1.041 | 1.722 | 51.3 |
| | **Network, $\eta$ = 0.3** | **−3.655** | 0.004 | −1.659 | 1.086 | 1.677 | 51.6 |
| 0.1% | Whalley-Wilmott, to its edge | −1.545 | | −0.316 | **0.498** | 0.324 | 115.5 |
| | **Network, $\eta$ = 0.3** | **−1.315** | 0.001 | **−0.309** | 0.516 | **0.318** | **105.2** |

The SE of a lead is about 0.05 under the fee, 0.03 at 1% and 0.01 at 0.1%, so every lead is at least 20 SEs. At 0.1% the three widths score the same.

- **Under proportional costs the gate changes nothing.** The networks match round 3.
- **Under the fee, the width is a trade-off.** Scored on the same paths, $\eta$ = 0.3 has a mean P&L 0.248 ± 0.004 better than $\eta$ = 0.1, and a CVaR 0.045 ± 0.016 worse. It trades a third less, and the fees it saves are the whole gain in the mean.
- **The target is learned at last.** At $\eta$ = 0.3 the median $\rho$ goes from its start of 0.5 to between 0.65 and 0.78 under the fee. Under proportional costs it stays near 0, as it should: 0.007 to 0.011 at 1%, and 0.007 to 0.013 at 0.1%.

### Stability

No run had a zero gradient or a skipped step, and 12 steps were clipped over the 36 runs. A run passes if, after epoch 10, no epoch is more than 0.5 dollars above its best validation loss:

| Cost | Gate width | Worst rise after epoch 10 ($) | Runs that pass |
|---|---|---|---|
| Fee | 0.03 | 0.37 to 0.72 | 1 of 4 |
| Fee | 0.1 | 0.24 to 0.32 | 4 of 4 |
| Fee | 0.3 | 0.21 to 0.94 | 3 of 4 |
| 1% | each | 0.04 to 0.10 | 12 of 12 |
| 0.1% | each | 0.01 to 0.02 | 12 of 12 |

The run that fails at 0.3 has one bad epoch, where its costs jump. It comes back the next epoch and then stays 0.1 to 0.2 above its best. Its saved network scores −4.718 on the test bank.

### No bucket is lost

A good average could hide a weak region. So I split the test paths into 18 groups by maturity, volatility and starting price. The network beats both bands in every group, at each of the three costs. Its smallest lead is still 3.8 SEs.

## Round 5: the start of $\rho$, the gate and longer training

All fee runs of this round use $\eta$ = 0.1, 4 seeds.

### The start of $\rho$

| Start of $\rho$ | Test CVaR 95% ($) | Seed sd ($) | Median $\rho$ at the end, over seeds |
|---|---|---|---|
| 0.1 | −4.665 | 0.023 | 0.33 to 0.70 |
| 0.3 | −4.688 | 0.028 | 0.49 to 0.71 |
| **0.5** | **−4.655** | 0.017 | 0.46 to 0.50 |
| 0.7 | −4.687 | 0.030 | 0.65 to 0.73 |
| 0.85 | −4.667 | 0.044 | 0.46 to 0.72 |

The start does not matter. Training moves $\rho$ away from it, and all five score within 4 cents. The default stays at 0.5.

### The gate against no gate

| Arm | Test CVaR 95% ($) | Seed sd ($) | Best epochs | Stable runs |
|---|---|---|---|---|
| **Gate** | **−4.655** | 0.017 | 37 to 50 | 4 of 4 |
| No gate | −4.892 | 0.052 | 4 to 21 | 2 of 4 |

The gate wins by 0.24, about 5 SEs. Its worst seed beats the best seed without it. Without the gate, the runs peak early and then drift.

### 75 epochs against 50

| Cost | 50 epochs, CVaR 95% ($) | 75 epochs, CVaR 95% ($) |
|---|---|---|
| Fee | −4.650 | −4.635 |
| 1% | −3.656 | −3.654 |
| 0.1% | −1.315 | −1.314 |

Two seeds each. The gains are smaller than the noise, so training stays at 50 epochs.

## Round 6: the gate's width against the CVaR level

Under the fee, $\eta$ = 0.3 has the better mean and $\eta$ = 0.1 the slightly better tail. A CVaR at a lower level $\alpha$ averages more paths, so it could give $\eta$ = 0.1 a better mean too. Every network is scored at CVaR 95%, over 4 seeds:

| Gate width $\eta$ | Trained at $\alpha$ | CVaR 95% ($) | Mean P&L ($) |
|---|---|---|---|
| 0.1 | 95% | −4.656 | −1.898 |
| **0.3** | **95%** | −4.701 | **−1.649** |
| 0.1 | 90% | −4.711 | −1.809 |
| 0.3 | 90% | **−4.642** | −1.806 |
| 0.1 | 80% | −4.776 | −1.725 |
| 0.3 | 80% | −4.777 | −1.762 |

- **A lower level does not help.** No other arm reaches the mean of $\eta$ = 0.3 trained at 95%, and at 80% the tail gets worse too.
- **$\eta$ = 0.3 at 95% becomes the default.** Its mean is the best by at least 7 cents, for a tail within 6 cents of the best. A seller who only cares about the tail would train at 90% instead.

## Sources

Each round has a folder in `artifacts/runs/hedging/`, which is not in the repository. It holds the training histories, the test reports and the analysis scripts with their outputs.

| Experiment | Folder | Compute time |
|---|---|---|
| First evaluation | `2026-11-17_baselines-eval` | minutes |
| Round 1, and the banks of every round | `2026-11-18_round1` | not recorded |
| Round 2 | `2026-11-19_round2` | not recorded |
| Round 3, and the finite differences | `2026-12-02_round3` | not recorded |
| The step-by-step probe | `2026-12-14_freeze-probe` | about 1 min per epoch |
| The confirmation runs | `2026-12-14_confirm-stable` | about 50 min |
| Round 4 | `2026-12-19_round4` | about 8 h |
| Round 5 | `2026-12-19_round5` | about 6.5 h |
| Round 6 | `2026-12-21_round6` | about 3.5 h |
| Realistic costs, in [hedging-training.md](hedging-training.md#realistic-costs) | `2026-12-29_realistic` | about 35 min for seeds 2 to 4, trained in parallel |
| Fresh paths, in [hedging-training.md](hedging-training.md#fresh-paths) | `2026-12-29_fresh-paths` | about 10 min |

The first checks were one-off runs, and their outputs were not kept. The commands for the default network are in [hedging-training.md, Reproducing the runs](hedging-training.md#reproducing-the-runs). Rounds 1 to 3 need the code of their time, commit `20f7a85`.
