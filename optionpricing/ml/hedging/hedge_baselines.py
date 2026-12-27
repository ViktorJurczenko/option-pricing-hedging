"""The baseline hedgers on a scenario bank: the features they read, and the tuning of their parameter.

`baselines.py` defines the policies on any `inputs` tensor. This module feeds them from a `HedgeDataset` and picks a
band's parameter on one. Training starts the network at the tuned band (`hedge_training.py`), and testing compares
the network with the tuned bands (`hedge_evaluation.py`).
"""

from collections.abc import Callable, Sequence

import torch
from tqdm import tqdm

from optionpricing.hedging.baselines import baseline_inputs, tune
from optionpricing.hedging.pnl import HedgeSettings, Policy
from optionpricing.hedging.risk import RiskMeasure
from optionpricing.ml.hedging.hedge_dataset import HedgeDataset, Hedger, hedge_bank

# Half-widths tried for `band_hedge`, in shares. 0 is the delta hedge. The grid is fine (0.0125 apart) from 0.05 to
# 0.125, around the 0.075 that scored best at 1% cost in the first evaluation, where a grid doubling at each step had
# stepped over it, and coarse out to 0.4 (docs/results/hedging-results.md, "First evaluation").
BAND_WIDTHS = (0.0, 0.025, 0.05, 0.0625, 0.075, 0.0875, 0.1, 0.1125, 0.125, 0.15, 0.175, 0.2, 0.4)
# Risk aversions tried for `whalley_wilmott`, in 1/dollars, from 0.1 to 10, around the 1.4 that scored best at 1% cost
# in the first evaluation, and finer between 0.3 and 3, where the score is nearly flat (same section).
RISK_AVERSIONS = (0.1, 0.3, 0.5, 0.7, 1.0, 1.4, 2.0, 3.0, 10.0)


def bank_baseline_inputs(batch: dict[str, torch.Tensor], strike: float) -> torch.Tensor:
    """The baselines' `inputs` (`baseline_inputs`) for a batch of a bank, from its stored surrogate Greeks.

    The bank stores gamma in shares per dollar already, so it is passed as is. The strike is not read: the
    baselines do not need it, and the argument is there to match `hedge_dataset.Features`.
    """
    return baseline_inputs(batch["spot"], batch["delta"], batch["gamma"], batch["time_left"], batch["rate"][:, None])


def baseline_hedger(policy: Policy) -> Hedger:
    """A baseline policy with the bank's baseline features."""
    return Hedger(policy, bank_baseline_inputs)


def tune_baseline(
    make_policy: Callable[[float], Policy],
    grid: Sequence[float],
    dataset: HedgeDataset,
    hedging: HedgeSettings,
    risk: RiskMeasure,
    batch_size: int,
    bar: tqdm | None = None,
) -> tuple[float, list[float]]:
    """Pick the parameter of a baseline family that scores best on a bank, by `risk`.

    The score is `-risk.loss` of the bank's P&L, so higher is better, and for CVaR it is the CVaR.

    Args:
        make_policy (Callable): builds a policy from one parameter value, as in `baselines.tune`.
        grid (Sequence[float]): the parameter values tried, at least one.
        dataset (HedgeDataset): the bank tuned on.
        hedging (HedgeSettings): how the hedges are booked.
        risk (RiskMeasure): the measure that ranks the values.
        batch_size (int): scenarios hedged at a time, >= 1. It only affects speed and memory.
        bar (tqdm | None): a progress bar advanced once per value scored.

    Returns:
        tuple[float, list[float]]: `(best, scores)`, as `baselines.tune`.

    Raises:
        ValueError: as `baselines.tune`, if `grid` is empty or a score is not finite.
    """

    def score(policy: Policy) -> float:
        result = -float(risk.loss(hedge_bank(baseline_hedger(policy), dataset, hedging, batch_size).pnl))
        if bar is not None:
            bar.update()
        return result

    return tune(make_policy, grid, score)
