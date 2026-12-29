# Results

Every result of the project on one page: one section per topic, with its takeaway, a key table where one helps, and a link to the full analysis. The topic files analyse each result and its limits, and most end with the commands that reproduce them.

The pricer comparison uses `S0 = K = 100`, `r = 5%`, `T = 1 year`, `σ = 20%`. The other topics give their protocol in their own file or under their table.

## Pricers agree with each other

European Monte-Carlo tracks Black-Scholes, and American Longstaff-Schwartz tracks the binomial tree within Monte-Carlo noise. With a European control variate, LSM prices the American call at exactly its Black-Scholes value.

Full results: [README](../README.md#pricing-models-agree-with-each-other).

## LSM delta and gamma up to expiry

The textbook LSM delta, the derivative of the regression fit, left the valid range up to 91.6% of the time just before maturity. A separate regression of pathwise deltas cut the out-of-the-money delta error from 0.2-0.9 to under 0.02.

Full results: [README](../README.md#lsm-delta-and-gamma-accurate-up-to-expiry).

## A neural pricer for American puts

How the MLP surrogate's configuration was chosen, decision by decision, from the teacher tree to the network's width.

| Puts on the scoring grid | Points | Mean error, 10⁻⁴ $ | Worst error, 10⁻⁴ $ | IV error, bp |
|---|---|---|---|---|
| near the money (`\|z\|` < 1) | 646 | 7.9 ± 0.3 | 166 ± 34 | 0.33 ± 0.01 |
| all | 2342 | 4.5 ± 0.4 | 166 ± 34 | 0.44 ± 0.04 |

Protocol: 5 seeds of the final configuration, scored against an independent 4000-step tree. Errors are at K = 100.

The typical error is $0.00045, under a twentieth of a cent. In batches, the surrogate prices at 6-9 µs per option, 360-510× faster than the 1000-step tree it learned from.

Full analysis: [surrogate.md](results/surrogate.md).

## The legacy surrogate

The first surrogate, trained on Longstaff-Schwartz prices, before the tree-trained one replaced it.

| Moneyness bucket | ITM (S < K) | ATM | OTM (S > K) |
|---|---|---|---|
| Current checkpoint, mean error against a fresh LSM run on the fixed horizon | 0.57% | 3.82% | 6.32% |

Continuous moneyness sampling, a smooth target and more paths per label took the in-the-money error from 9.5% to 0.78%. The same checkpoint scores 0.57% on the benchmark with the fixed horizon. Part of the remaining error is a label bias from a simulator bug, since fixed.

Full analysis: [legacy-surrogate.md](results/legacy-surrogate.md).

## Deep Hedging

A small neural network that hedges a sold American put under trading costs, trained directly on the P&L it ends with. It is scored by its conditional value at risk (CVaR), the mean P&L of the worst 5% of paths, on 20,000 test paths, next to the best hedge without a network, a tuned Whalley-Wilmott band.

| Cost | Whalley-Wilmott, 95% CVaR ($) | Network, 95% CVaR ($) | Tail loss saved |
|---|---|---|---|
| 0.005% and a 0.1-cent fee (realistic) | -1.13 | **-1.03** | 9% |
| 0.1% | -1.55 | **-1.32** | 15% |
| 1% | -4.61 | **-3.66** | 21% |
| 1% and a 5-cent fee per trade | -6.33 | **-4.70** | 26% |

Protocol: one contract per path (`T` 3 months to 1 year, `σ` 15-30%, `r` 2-6%, `S_0/K` 0.9-1.1), test bank seed 3, bands tuned on CVaR on a validation bank of 10,000 paths (seed 2). The network's scores are means over 4 training seeds. P&L in dollars at K = 100, higher is better.

The network has the best tail at every cost. With the 5-cent fee it also has the best mean P&L, and trades least. At 1% it pays about 6.5 cents more in costs per path than the band for its milder tail. On two fresh sets of 20,000 paths, the lead stays within about one percentage point of the test paths' ([Fresh paths](results/hedging-training.md#fresh-paths)).

Results and discussion: [README](../README.md#deep-hedging-a-hedger-trained-through-its-pl). How the model is built: [hedging-training.md](results/hedging-training.md). The experiments: [hedging-rounds.md](results/hedging-rounds.md).

## Legacy hedging model (SAC)

The project's first hedger, a Soft Actor-Critic agent, against delta hedging and no-trade bands. It is kept for one later comparison with Deep Hedging. These numbers are distorted by two accounting bugs in its environment, so they are not comparable with the Deep Hedging results above.

| Policy, 1% cost + $0.05 per trade | Call: 95% CVaR, ×K | Put: 95% CVaR, ×K |
|---|---|---|
| Daily delta | -0.380 | -0.390 |
| Best fixed band | -0.148 | -0.146 |
| **RL, learned band** | **-0.145 to -0.147** | **-0.132 to -0.138** |

Protocol: 2,000 test episodes, RL ranges over 4 training seeds.

In that environment, a learned no-trade band matched or beat the best hand-tuned band in both cost regimes tested, without any tuning.

Full analysis: [hedging-rl.md](results/hedging-rl.md), and the baselines alone over a grid of costs in [hedging-costs.md](results/hedging-costs.md).
