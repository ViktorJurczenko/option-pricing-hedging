"""Tests for optionpricing.ml.hedging.hedge_baselines: the baselines on a scenario bank and their tuning."""

import io

import numpy as np
import pytest
import torch
from tqdm import tqdm

from optionpricing.hedging.baselines import band_hedge
from optionpricing.hedging.pnl import HedgeSettings
from optionpricing.hedging.risk import RiskMeasure, cvar, variance
from optionpricing.ml.hedging.hedge_baselines import baseline_hedger, tune_baseline
from optionpricing.ml.hedging.hedge_dataset import HedgeDataset, hedge_bank
from tests.helpers import write_hedge_bank, write_put_surrogate

WIDTHS = (0.0, 0.1, 0.4)


@pytest.fixture(scope="module")
def valid(tmp_path_factory):
    """A small validation bank, in float64."""
    out = tmp_path_factory.mktemp("banks")
    surrogate = write_put_surrogate(out / "surrogate.pth")
    return HedgeDataset(write_hedge_bank(out, surrogate, "--split", "val"), dtype=torch.float64)


@pytest.mark.parametrize("objective", ["cvar", "variance"])
def test_tune_baseline_picks_the_width_that_scores_best_on_validation(valid, objective):
    hedging, risk = HedgeSettings(proportional=0.01), RiskMeasure(objective)
    bar = tqdm(total=len(WIDTHS), file=io.StringIO())  # a disabled bar would not count
    best, scores = tune_baseline(band_hedge, WIDTHS, valid, hedging, risk, 4, bar)
    # The reference scores each width directly: CVaR on the P&L scale, the variance negated (higher is better).
    expected = []
    for width in WIDTHS:
        pnl = hedge_bank(baseline_hedger(band_hedge(width)), valid, hedging, 4).pnl
        expected.append(float(cvar(pnl, 0.95)) if objective == "cvar" else -float(variance(pnl)))
    assert scores == pytest.approx(expected)
    assert best == WIDTHS[int(np.argmax(expected))]
    assert bar.n == len(WIDTHS)
