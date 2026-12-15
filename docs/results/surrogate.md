# The American-put surrogate

An American put has no closed-form price. A binomial tree prices it in milliseconds, too slow when a hedger needs a price at every step of thousands of paths. The surrogate is a small neural network that learns the tree's prices and answers in microseconds per option in a batch. This page explains how it was built: the data, the loss, the network, and how accurate the result is. Every choice was measured, most over several training seeds. The results were measured 2026-10-22 to 2026-11-10 and are **not re-verified** since. The commands are at the end, and the shipped model's own numbers are in the [README](../../README.md#mlp-surrogate-a-neural-pricer-for-american-puts).

**Units.** Prices are per unit of strike in the code. Price errors are at $K$ = 100. In the tables they are in **$10^{-4}$ \$**, a hundredth of a cent, so 7.9 means \$0.00079. Delta errors are in units of $10^{-5}$. Implied-vol (IV) errors are in basis points (bp) of volatility. "± x" is the standard deviation (sd) over seeds.

## Contents

| Section | In short |
|---|---|
| [The dataset](#the-dataset) | $2^{19}$ puts priced by a 1000-step binomial tree, sampled in $z$, scored on a separate grid against a 4000-step tree. |
| [The loss and the training](#the-loss-and-the-training) | The network learns the early-exercise premium and its delta, with the delta term at weight 0.3, for 400 epochs. |
| [The architecture](#the-architecture) | 4 layers of 128 smooth units and a softplus output that starts at the mean premium. Width 256 is no better. |
| [Results](#results) | A typical error of $0.00045, and 360-510× faster than the tree in batches. |
| [Limits](#limits) | Rates near zero are the weakest region. |

## The dataset

### The teacher: a 1000-step binomial tree

The teacher is the pricer that labels the dataset. I compared three binomial trees: plain Cox-Ross-Rubinstein (CRR), binomial Black-Scholes (BBS), which uses Black-Scholes over the last step, and BBS with Richardson extrapolation (BBSR), which takes $2P(N) - P(N/2)$. They were tested on 120 seeded random puts over the domain, plus 21 in a hard corner ($m$ 0.95-1.05, $T$ = 0.25, $\sigma$ = 0.05), against BBSR at 20000 steps. Errors at 1000 steps:

| Method | Price error, worst / mean | Delta error, worst / mean |
|---|---|---|
| CRR | 55 / 5.8 | 22 / 1.7 |
| BBS | 21 / 3.6 | 29 / 1.5 |
| **BBSR** | 32 / **0.96** | 83 / **1.4** |

Price errors in $10^{-4}$ \$, delta errors in $10^{-5}$.

- **BBSR has the lowest mean price error**, about 4× below BBS and 6× below CRR. Its worst error, $0.0032, is far below what the network reaches.
- **It barely zig-zags.** CRR's price moves by $0.0087 between 1000 and 1001 steps. BBSR's moves by $0.00015 between 1000 and 1002.
- **1000 steps are enough.** 2000 steps halve the teacher's worst error, but each put then takes 3.5× as long to price. The gain would not show, because the trained network's own errors are far larger: its worst on the test grid is $0.0166. At 1000 steps a put takes a few milliseconds ([Speed](#speed)), so pricing the whole dataset stays cheap.

### Sampling in $z$

Each row of the dataset is one put contract: its parameters $m$, $T$, $r$ and $\sigma$, with the teacher's price and delta. The domain is $T$ from 1 week to 5 years and $\sigma$ from 5% to 60% (both log-uniform), and $r$ from 0 to 8% (uniform). The points come from a Sobol sequence, which fills the space more evenly than random draws. Moneyness is not drawn directly. The generator draws the distance to the strike in standard deviations,

$$
z = \frac{\ln m}{\sigma \sqrt{T}}
$$

uniformly in [-3.5, 3], with $m$ capped to [0.4, 2.5] (`map_to_domain` in `optionpricing/ml/surrogate/tree/generate_tree_dataset.py`).

**Why not log-uniform $m$.** On (0.4, 1.6) it puts 66% of the puts in the money, and 44% of all rows would be exercised immediately, where the price is the payoff and needs no network.

### Which puts are kept

Two parts of the dataset looked like candidates for trimming. About 28% of the rows are puts exercised immediately, whose price is simply the payoff. And the shortest maturities might cost the network accuracy on the longer ones. I tested both. Each check retrains the final loss and output (see below) on a regenerated dataset of $2^{19}$ rows, so only the data differs (seeds 42-44, before the [output-initialization fix](#output-initialization)).

**Every exercised row stays.** Keeping a quarter of the puts exercised immediately (9% of rows instead of 28%), scored on the full grid:

| Exercised rows | Error near the money | Error over the grid | Worst error | IV error (bp) |
|---|---|---|---|---|
| all | 9 ± 1 | 6 ± 2 | 349 ± 240 | 0.59 ± 0.04 |
| a quarter | 10 ± 2 | 8 ± 1 | 445 ± 79 | 0.65 ± 0.04 |

Price errors in $10^{-4}$ \$.

The error elsewhere does not fall, and the worst point, among the exercised puts on every seed, gets worse.

**One model from 1 week.** A model trained from 3 months is more accurate beyond 3 months, scored on a grid from 3 months to 5 years:

| Trained on $T$ | Error near the money | Error over the grid | Worst error | IV error (bp) |
|---|---|---|---|---|
| 1 week to 5 years | 12 ± 2 | 8 ± 2 | 349 ± 240 | 0.64 ± 0.05 |
| 3 months to 5 years | 8 ± 1 | 6 ± 1 | 128 ± 22 | 0.50 ± 0.02 |

Price errors in $10^{-4}$ \$.

Part of its lead may come from its 1.9× more rows per unit of $\ln T$ there. I kept the single model anyway, for simplicity. A model from 3 months would send every shorter put to the tree, at milliseconds instead of microseconds, or need a second network with its own checkpoint and routing. The accepted cost is 1.3-2.7× the error beyond 3 months. This grid was not re-measured after the fix, and the gap on the worst point is likely smaller now: the fixed single model's worst point beyond 3 months is $0.0126-0.0217 on the full grid.

### The test grid

Every model is scored on a factorial grid of 2342 puts: 27 values of $z$ × 6 of $\sigma$ × 8 maturities from 1 week to 5 years × $r$ in {2%, 6%}. The reference price is a 4000-step BBSR tree, not the 1000-step teacher. So a score measures the distance to the true price, not how well the network copies its teacher's errors. This is `evaluate_grid` in `optionpricing/ml/surrogate/tree/tree_evaluation.py`, which `test-ml` and the ablation runner both print.

| Measure | Question it answers |
|---|---|
| Mean error near the money ($\lvert z \rvert < 1$) | How far off is a typical price where options trade most? The headline number. |
| Mean error by maturity and over the grid | Is any region weak? One average would hide it behind nearly worthless puts. |
| Worst error on the grid | What is the largest miss on these puts? |
| IV error | How large is the error in the units traders quote? |
| Delta error | Can the surrogate's delta be used to hedge? |
| No-arbitrage violation rate | Does the price fall and stay convex in $m$, and rise with $T$ and $\sigma$, as any put price must? The rate is the share of grid puts not exercised immediately that break one of these by more than $10^{-4}$ of the strike. |

**The IV error** asks how far $\sigma$ would have to move for the true price to equal the surrogate's. To first order, at each grid point, with its own vega $\mathcal{V}$:

$$
\text{IV error} = \frac{\lvert V_{\text{surrogate}} - V_{\text{reference}} \rvert}{\mathcal{V}}
$$

It puts options of very different prices on one scale. The same $0.0008 error is 0.21 bp on a 1-year at-the-money put but 1.45 bp on a 1-week one, which has 7× less vega. For scale, a one-cent tick on the 1-year put is 2.6 bp. Points with vega below $0.01 per vol point (`MIN_IV_VEGA`) and puts exercised today are left out, since their price barely depends on $\sigma$.

**Mean absolute error.** Training minimizes a squared error, which suits an optimizer. The report uses the mean absolute error instead, so that the numbers stay in dollars and read directly as the typical miss on a put. A squared error is in squared dollars, which mean nothing to a reader.

**The 2 sd rule.** A run's result depends on its seed (initialization, batch order, data split), so each configuration is trained on several seeds. A difference counts as real only if it exceeds about 2 seed sd, taken as the larger of the two configurations' sd. A configuration with widely spread results cannot win on its lucky seeds.

## The loss and the training

### What the network learns

An American put is worth at least the European put, which has a closed form. The gap between them is the early-exercise premium, what the right to exercise early is worth. The network learns only that premium, per unit of strike:

$$
p = \frac{V^{A} - V^{E}}{K}
$$

The price is then Black-Scholes plus the network's premium, and delta and gamma come from automatic differentiation through the same sum. The inputs are six features of the put, standardized: $\ln m$, $\ln T$, $\ln \sigma$, $r$, $\sigma\sqrt{T}$ and $z$ (`build_features` in `tree_dataset.py`).

**Why the premium.** Black-Scholes already carries most of the price's shape, so the network only learns what early exercise adds, about 1% of the strike on average. Black-Scholes is smooth, so subtracting it adds no kink. Subtracting the payoff instead would stamp its kink at the strike onto the target ([B-001](../../.claude/BUGS.md#b-001-ml-surrogate-pricers-target-had-a-self-inflicted-kink-at-atm)). The premium is also in theory never negative, which the output layer uses ([The architecture](#the-architecture)).

### The loss

The loss has two mean squared error (MSE) terms, each divided by its target's variance over the training rows:

$$
\mathcal{L} = \frac{\mathrm{MSE}(\hat p, p)}{\mathrm{var}(p)} + \lambda_\Delta \frac{\mathrm{MSE}(\partial_m \hat p, \partial_m p)}{\mathrm{var}(\partial_m p)}
$$

Here $\hat p$ is the network's premium and $p$ the teacher's. $\partial_m p$ is the premium's delta, the American delta minus the European one.
- **The premium term fits the values.** On its own it pins the network down at the $2^{19}$ rows and leaves it free in between.
- **The delta term fits the slopes.** This is the differential machine learning idea of Huge and Savine (2020). Each row also tells the network which way the price moves, so delta and gamma come out right, not only the price. The network's delta is computed by autograd through the features, and training differentiates it once more (`labeled_loss` in `tree_training.py`).
- **The variances make both terms unitless.** The premium is around $10^{-2}$ per unit of strike and its delta around $10^{-1}$, so raw squared errors would weigh them by their size. With the variances, $\lambda_\Delta$ = 1 weighs both terms equally.

### The delta weight and what was left out

Each variant changes one setting of the configuration at the time ($\lambda_\Delta$ = 1, a linear output, SiLU (sigmoid linear unit) activations, no finish by L-BFGS (limited-memory BFGS, a quasi-Newton optimizer), no shape penalty). Protocol: $2^{19}$ rows, 400 epochs, seeds 42-44, before the output-initialization fix. Three seeds give only a rough sd, and several gaps are within 1-2 sd.

| Variant | Error near the money | Error over the grid | Worst error | IV error (bp) | Delta error near the money | Violations (%) | Training (min) |
|---|---|---|---|---|---|---|---|
| $\lambda_\Delta$ = 1 (baseline) | 12 ± 1 | 9 ± 1 | 223 ± 28 | 1.41 ± 0.30 | 18 ± 4 | 0.73 ± 0.12 | 28 |
| **$\lambda_\Delta$ = 0.3** | **9 ± 1** | **7 ± 1** | 263 ± 99 | **0.97 ± 0.19** | 20 ± 4 | 0.55 ± 0.34 | 29 |
| $\lambda_\Delta$ = 0 | 15 ± 1 | 11 ± 0 | 417 ± 92 | 1.86 ± 0.05 | 121 ± 19 | 0.83 ± 0.07 | 14 |
| $\lambda_\Delta$ = 3 | 14 ± 4 | 11 ± 4 | 328 ± 133 | 1.84 ± 0.53 | 18 ± 2 | 0.83 ± 0.61 | 29 |
| L-BFGS finish, 200 steps | 11 ± 1 | 8 ± 0 | 235 ± 22 | 1.20 ± 0.12 | 17 ± 3 | 0.73 ± 0.12 | 34 |
| shape penalty 0.1 | 15 ± 3 | 14 ± 4 | 217 ± 76 | 2.36 ± 1.01 | 20 ± 2 | 0.47 ± 0.13 | 75 |

Price errors in $10^{-4}$ \$, delta errors in $10^{-5}$.

- **A weight of 0.3 prices best.** The error near the money falls from $0.0012 (weight 1) to $0.0009 (weight 0.3), about 3 baseline sd, at no cost to delta.
- **The delta term helps the price too.** Without it, delta is ~7× worse and the price ~25% worse. A weight of 3 is worse again.
- **The L-BFGS finish stays off.** It gains less than 1 sd for 5 more minutes.

**The shape penalty.** Any put price must fall and stay convex in $m$, and rise with $T$ and $\sigma$. The shape penalty adds to the loss the squared amount by which the network's price breaks these conditions, at random points of the domain. I tried it at weight 0.1 to bring the violations down. As the table shows, it only lowered them from 0.73% to 0.47%, priced worse on average and took 2.6× the training time, so I removed it.

### Training length: 400 epochs

Training uses Adam, batches of 1024 rows, and a cosine decay of the learning rate from $10^{-3}$ to $10^{-5}$. With 200 epochs, every doubling of the dataset from $2^{15}$ to $2^{19}$ rows roughly halved the error. But at a fixed number of epochs, a bigger dataset also gets more optimizer steps, and every run was still improving at its last epoch. Separating the two ($\lambda_\Delta$ = 1, linear output, seed 42):

| Run | Error near the money | Error over the grid | IV error (bp) |
|---|---|---|---|
| $2^{19}$ rows, 200 epochs | 22 | 14 | 2.46 |
| $2^{18}$ rows, 400 epochs (same steps) | 18 | 14 | 2.30 |
| **$2^{19}$ rows, 400 epochs** | **12** | **11** | **1.75** |
| $2^{19}$ rows, 800 epochs | 19 | 17 | - |

Price errors in $10^{-4}$ \$.

Half the data with the same steps is as good, and twice the steps cuts the error near the money by ~45%. So the dataset stays at $2^{19}$ rows and training gets longer. **800 epochs went too far.** Its error near the money was $0.0019, against $0.0012 at 400 epochs (its IV error was not recorded). Past 400 epochs, the validation root mean squared error (RMSE) of the delta kept falling (−28%) while that of the premium rose (+38%), and the loss, which sums both, picked that trade.

## The architecture

### The network

The network has 4 hidden layers of 128 units with SiLU activations, then one output, about 50k weights. It has no BatchNorm or Dropout, so each row's output depends on that row only, which the autograd Greeks need (`MLP` in `tree_model.py`). Two choices follow from the loss. Same protocol as the table above. The violations column is the share of grid puts where the price breaks a no-arbitrage condition ([The test grid](#the-test-grid)):

| Variant | Error near the money | Error over the grid | Worst error | IV error (bp) | Delta error near the money | Violations (%) |
|---|---|---|---|---|---|---|
| baseline (linear output, SiLU) | 12 ± 1 | 9 ± 1 | 223 ± 28 | 1.41 ± 0.30 | 18 ± 4 | 0.73 ± 0.12 |
| softplus output | 11 ± 1 | 10 ± 2 | 331 ± 41 | 0.80 ± 0.18 | 17 ± 2 | 0.06 ± 0.06 |
| ReLU (rectified linear unit) | 311 ± 88 | 210 ± 52 | 5425 ± 1607 | 33.0 ± 13.0 | 569 ± 53 | 8.54 ± 1.16 |
| **softplus + $\lambda_\Delta$ = 0.3** | **9 ± 1** | **6 ± 2** | 349 ± 240 | **0.59 ± 0.04** | **16 ± 2** | **0.02 ± 0.04** |

Price errors in $10^{-4}$ \$, delta errors in $10^{-5}$.

- **The softplus output forces the premium to be positive**, as the true premium is. The violations fall from 0.73% (linear) to 0.06% (softplus), and the tree labels' tiny negative dips (down to −$0.00027) do not stop it from fitting. Its cost was a worse worst point, which the [output-initialization fix](#output-initialization) later removed.
- **ReLU fails**, with ~25× the error. It is piecewise linear, so its gamma is 0 almost everywhere.
- **Combined, the gains add up**: the price of $\lambda_\Delta$ = 0.3, the violations of softplus and the lowest IV error. Its worst point still depended on the seed ($0.0163 to $0.0620).

### Output initialization

At width 256, every seed's softplus output stopped learning in its first epoch ([B-036](../../.claude/BUGS.md#b-036-width-256-softplus-surrogate-stopped-learning-in-its-first-epoch)). Before training, the output weights are small, so the network predicts nearly one constant $c$ for every input. For a constant, the premium term of the loss is

$$
1 + \frac{(c - \bar y)^2}{\mathrm{var}(y)}
$$

with $\bar y$ the mean premium and $\mathrm{var}(y)$ its variance. PyTorch's default bias starts a softplus output at $c \approx \mathrm{softplus}(0)$ = 0.69, against $\bar y$ = 0.0116. That is a premium term of ~530. Adam's first large steps then push every output into the region where the softplus is flat and its gradient vanishes. At width 256 the outputs were there by step 17 and never came back.

**The fix.** `initial_model` in `tree_training.py` sets the output bias $b$ so that the network starts at the mean premium, $\mathrm{softplus}(b) = \bar y$, that is $b = \ln(e^{\bar y} - 1)$. The initial premium term is then ~1 at any width and seed. The linear output has no flat region, so it keeps PyTorch's default. Measured on 16384 training rows, then over the first 656 steps (seeds 42 / 43, learning rate $10^{-3}$):

| Configuration | Initial premium term, median of seeds 0-9 | Collapses? | Loss at step 640 |
|---|---|---|---|
| width 128, default bias | 513 | nearly, recovers after ~100-140 steps | 7.3e-2 / 9.6e-2 |
| width 256, default bias | 523 | **yes, by step 17** | 1.75 / 1.92 |
| width 256, learning rate 3e-4 | | no | 0.11 / 0.15 |
| width 256, warm-up over epoch 1 | | no | 6.5e-2 / 0.11 |
| **width 128, bias at the mean premium** | 0.97 | no | **6.9e-3 / 9.1e-3** |
| **width 256, bias at the mean premium** | 0.98 | no | **2.6e-3 / 4.9e-3** |

**Why not a lower learning rate or a warm-up?** Both avoid the collapse. But the start stays ~500× too high, and each adds a setting to tune per width. After 2 epochs at width 256, the warm-up's loss is still 20-25× the fixed start's.

**The fix also improves width 128.** Against the 5 width-128 runs trained before it:

| Width-128 runs | Error near the money | Error over the grid | Worst error | IV error (bp) | Violations (%) |
|---|---|---|---|---|---|
| default bias | 8.6 ± 0.7 | 6.6 ± 1.8 | 285 ± 193 | 0.60 ± 0.03 | 0.01 ± 0.03 |
| **bias at the mean premium** | **7.9 ± 0.3** | **4.5 ± 0.4** | **166 ± 34** | **0.44 ± 0.04** | 0.07 ± 0.05 |

Price errors in $10^{-4}$ \$.

The IV error falls by 4 seed sd. The worst point stops depending on the seed: every seed's is now a put near the money beyond 3 months. The slight rise in violations is about 1 sd. The ablations above trained before this fix, so their numbers are valid as measured but do not reproduce from the current code.

### Width: 128 units

The final loss and output at width 128 (50561 weights) or 256 (199425), with the fix, $2^{19}$ rows, 400 epochs, seeds 42-46:

| Width | Error near the money | Error over the grid | Worst error | IV error (bp) | Error beyond 3 months | Training (min) |
|---|---|---|---|---|---|---|
| **128** | 7.9 ± 0.3 | 4.5 ± 0.4 | 166 ± 34 | 0.44 ± 0.04 | 9.0 ± 0.7 | **29** |
| 256 | 7.1 ± 1.4 | 4.8 ± 1.0 | 160 ± 29 | 0.43 ± 0.09 | 8.1 ± 1.6 | 76 |

Price errors in $10^{-4}$ \$.

- **Width 256 does not pass the 2 sd rule.** It is at most 0.6 sd better on any error, beyond 3 months included.
- **Its gain near the money comes from three seeds.** Seeds 42-44 have the lowest errors measured ($0.00058-0.00064). Seeds 45 and 46 stopped early on patience (epochs 354 and 366) and are no better than width 128. Its spread is about twice as wide.
- **It costs 2.6× the training time** and about 3× the batch price. One step on 1024 rows takes 12.5 ms at width 128 and 31.4 ms at width 256 (2 threads).
- **One caveat.** 400 epochs were chosen at width 128, and a longer schedule could favour width 256. That was not tested.

## Results

### Accuracy on the test grid

The final configuration, now `TrainConfig`'s default, is $\lambda_\Delta$ = 0.3 with a softplus output at width 128. The 5 width-128 runs above already are this configuration, trained by the same `train_surrogate` call as `train-ml`, so it was not retrained. The shipped checkpoint, `artifacts/checkpoints/put_surrogate.pth`, is seed 43, the median seed on IV error, so its numbers stay typical. Over the 5 seeds:

| Puts | Points | Mean error | Worst error | IV error (bp) | Delta error |
|---|---|---|---|---|---|
| near the money ($\lvert z \rvert < 1$) | 646 | 7.9 ± 0.3 | 166 ± 34 | 0.33 ± 0.01 | 13 |
| $T$ < 1 month | 494 | 0.8 ± 0.2 | 12 ± 2 | 0.28 ± 0.06 | 5.5 |
| $T$ 1-3 months | 455 | 1.5 ± 0.1 | 14 ± 4 | 0.31 ± 0.06 | 4.0 |
| $T$ ≥ 3 months | 690 | 9.0 ± 0.7 | 166 ± 34 | 0.61 ± 0.05 | 14 |
| exercised today | 703 | 4.5 ± 0.7 | 114 ± 32 | - | 9.4 |
| all | 2342 | 4.5 ± 0.4 | 166 ± 34 | 0.44 ± 0.04 | 8.9 |

Price errors in $10^{-4}$ \$, delta errors in $10^{-5}$.

The maturity rows are the puts not exercised today.

- **The typical error is $0.00045**, under a twentieth of a cent, and 0.44 bp of implied volatility.
- **Short maturities are the most accurate**, in dollars and in implied vol. A short put is cheap, so its premium is small and an error on it is small too.
- **The price surface has the right shape.** On the puts not exercised immediately, it falls and is convex in $m$ and rises with $\sigma$ at every grid point. It rises with $T$ at all but 0-0.12% of them.
- **The payoff floor** answers about half of the exercised-today points (49% ± 9%), where the true price is the payoff, and under 1% of the others.

### Speed

On an idle machine, the shipped model prices the grid in one call at 6-9 µs per option, against 3.1-3.2 ms for the 1000-step teacher tree: 360-510× faster. One option per call takes 2.1-2.3 ms, no faster than the tree, because the autograd passes for delta and gamma dominate. The gain needs batches.

## Limits

**Rates near zero.** The grid's rates (2% and 6%) never reach the domain's low edge. On the test split, grouped by $r$ (seeds 42-44, before the fix, not re-measured):

| $r$ | Rows | Mean error | Worst error | Share above 1 cent |
|---|---|---|---|---|
| below 0.2% | ~2600 | 15-20 | 960-1110 | 3.0-4.7% |
| 0.2-0.5% | ~3900 | 5-7 | 140-180 | 0.2-0.4% |
| 0.5-2% | ~19600 | 4-5 | 140-170 | 0.02-0.04% |
| 2-8% | ~78700 | 4-6 | 380-440 | 0.12-0.16% |

Price errors in $10^{-4}$ \$.

The largest errors are long-dated, deep in-the-money puts at $r$ below 0.05%. The cause is unknown. I accept it as a known limitation, since rates are not expected back near zero soon.

## Reproducing the runs

```
python -m optionpricing.ml.surrogate.tree.generate_tree_dataset                       # the 2^19-row dataset
python -m optionpricing.ml.experiments.run_ablations                                  # every one-change variant and the combined one, seeds 42-44
python -m optionpricing.ml.surrogate.tree.generate_tree_dataset --T_min 0.25 --output_dir artifacts/data/T0.25
python -m optionpricing.ml.surrogate.tree.generate_tree_dataset --exercised_keep 0.25 --output_dir artifacts/data/exercised_0.25
python -m optionpricing.ml.experiments.run_ablations --variants exercised_0.25
python -m optionpricing.ml.experiments.run_ablations --variants lambda_delta_0.3_softplus T_from_0.25 --grid_T_min 0.25 --out_dir artifacts/runs/surrogate/2026-11-01_ablations-T-min-0.25
python -m optionpricing.ml.experiments.run_ablations --variants lambda_delta_0.3_softplus lambda_delta_0.3_softplus_width_256 --seeds 42 43 44 45 46 --out_dir artifacts/runs/surrogate/2026-11-10_ablations-b036-rerun   # ~2.5 h
python main.py test-ml --seed 43                                                      # the shipped model
```

Each ablation run writes its model, report and metrics under `--out_dir` (default `artifacts/runs/surrogate/2026-10-28_ablations`). The teacher study, the learning curve, the initialization measurements and the near-zero-rate grouping were measured with ad hoc scripts that are not in the repository.
