"""Tests for optionpricing.ml.hedging.hedge_training: the Deep Hedging training loop and its validation checkpoint."""

import math
import re
from dataclasses import asdict

import numpy as np
import pytest
import torch

import optionpricing.ml.hedging.hedge_training as training
from optionpricing.hedging import baselines
from optionpricing.hedging.baselines import band_hedge
from optionpricing.hedging.pnl import HedgeOutcome, HedgeSettings
from optionpricing.hedging.risk import RiskMeasure
from optionpricing.hedging.trades import band_trade
from optionpricing.ml.hedging.hedge_dataset import HedgeDataset, hedge_bank
from optionpricing.ml.hedging.hedge_evaluation import BAND_WIDTHS, baseline_hedger
from optionpricing.ml.hedging.hedge_model import (
    FEATURES,
    RHO_MAX,
    TARGET_LOGIT,
    BandNetwork,
    network_hedger,
)
from optionpricing.ml.hedging.hedge_training import (
    FEE_INIT_RHO,
    GUARD_FACTOR,
    GUARD_WARMUP,
    MAX_HALF_WIDTH,
    MIN_HALF_WIDTH,
    HedgeTrainConfig,
    spike_cap,
    train_hedging_model,
)
from tests.helpers import write_hedge_bank, write_put_surrogate

# Small and quick: 8 scenarios of 5 to 12 days, 4 per batch so an epoch has 2 steps. A 1% cost makes the band
# matter, so training has something to change.
QUICK = dict(depth=1, width=8, epochs=3, batch_size=4, lr=1e-2)
# A heavy fixed fee: the untrained delta hedge pays a fee on every date, so the loss falls by dollars in a few steps.
HEAVY_FEE = HedgeSettings(proportional=0.01, fixed=0.5, kappa=0.02)
# The untrained network's rho without a fee, 0.006: it trades almost to the edge.
EDGE_RHO = RHO_MAX * torch.sigmoid(torch.tensor(TARGET_LOGIT)).item()


def config(proportional=0.01, objective="cvar", hedging=None, **overrides):
    hedging = hedging or HedgeSettings(proportional=proportional)
    return HedgeTrainConfig(**{**QUICK, **overrides}, hedging=hedging, risk=RiskMeasure(objective))


@pytest.fixture(scope="module")
def banks(tmp_path_factory):
    """Paths of a train bank and a validation bank generated with the same settings."""
    out = tmp_path_factory.mktemp("banks")
    surrogate = write_put_surrogate(out / "surrogate.pth")
    return write_hedge_bank(out, surrogate), write_hedge_bank(out, surrogate, "--split", "val")


def train(banks, checkpoint_path=None, **overrides):
    return train_hedging_model(*banks, config(**overrides), checkpoint_path)


def valid_score(model, dataset, cfg):
    """The validation risk of `model`, booked independently of the training loop's own validation."""
    outcome = hedge_bank(network_hedger(model), dataset, cfg.hedging, cfg.batch_size)
    return float(cfg.risk.loss(outcome.pnl))


def band_score(half_width, dataset, cfg):
    """The risk of the constant band `band_hedge(half_width)` on `dataset`, booked as the test's baselines are."""
    outcome = hedge_bank(baseline_hedger(band_hedge(half_width)), dataset, cfg.hedging, cfg.batch_size)
    return float(cfg.risk.loss(outcome.pnl))


def start_band_score(half_width, dataset, cfg, rho=EDGE_RHO):
    """The risk of the band the untrained network is: `half_width` on both sides, and a trade to the edge crossed,
    then `rho` of the way on to delta. Built from `band_trade` directly, independently of the network. The default
    `rho` is the start without a fee: under a fixed fee the network starts at `FEE_INIT_RHO`, so pass it."""

    def policy(inputs, position):
        delta = inputs[:, baselines.DELTA]
        lower, upper = delta - half_width, delta + half_width
        edge = torch.clamp(position, lower, upper)
        return band_trade(position, lower, upper, edge + rho * (delta - edge)).position

    outcome = hedge_bank(baseline_hedger(policy), dataset, cfg.hedging, cfg.batch_size)
    return float(cfg.risk.loss(outcome.pnl))


def spy_on_steps(monkeypatch, change=None):
    """Record each training step's batch P&L, threshold and scenarios.

    `change(call, outcome)` may replace a step's outcome, `call` counting the training loop's batches from 0.
    Validation and tuning hedge through `hedge_bank`, which this does not touch.

    Returns:
        `(thresholds, batches)`: the `(pnl, w)` of each CVaR step, and the scenario indices of each batch.
    """
    thresholds, batches = [], []
    hedge_batch, cvar_loss = training.hedge_batch, training.cvar_loss

    def batch(hedger, dataset, idx, settings):
        outcome = hedge_batch(hedger, dataset, idx, settings)
        if change is not None:
            outcome = change(len(batches), outcome)
        batches.append(idx.tolist())
        return outcome

    def loss(pnl, w, alpha):
        thresholds.append((pnl.detach().clone(), torch.as_tensor(w).detach().clone()))
        return cvar_loss(pnl, w, alpha)

    monkeypatch.setattr(training, "hedge_batch", batch)
    monkeypatch.setattr(training, "cvar_loss", loss)
    return thresholds, batches


def scaled(outcome, factor):
    """`outcome` with its P&L times `factor`, so its gradient is `factor` times as large (NaN for a NaN factor)."""
    return HedgeOutcome(outcome.pnl * factor, outcome.costs, outcome.positions)


def logit(half_width):
    """The band logit whose softplus is `half_width`."""
    return math.log(math.expm1(half_width))


# training


def test_a_run_is_reproduced_from_its_seed(banks):
    first, second = train(banks), train(banks)
    assert first.history == second.history and first.init_half_width == second.init_half_width
    for a, b in zip(first.model.state_dict().values(), second.model.state_dict().values(), strict=True):
        assert torch.equal(a, b)


def test_epoch_zero_scores_the_untrained_network_and_the_best_epoch_is_returned(banks):
    result = train(banks)
    cfg = config()
    valid = HedgeDataset(banks[1])
    torch.manual_seed(cfg.seed)  # the initialization train_hedging_model draws
    weights = BandNetwork(result.model.mean, result.model.std, cfg.depth, cfg.width, logit(result.init_half_width))
    assert result.history[0]["epoch"] == 0 and math.isnan(result.history[0]["train_loss"])
    assert result.history[0]["valid_score"] == pytest.approx(valid_score(weights, valid, cfg))
    scores = [h["valid_score"] for h in result.history]
    assert len(scores) == cfg.epochs + 1
    assert result.best_epoch == int(np.argmin(scores))
    assert valid_score(result.model, valid, cfg) == pytest.approx(min(scores))


def test_training_lowers_the_objective_at_a_cost(banks):
    # Started at the delta hedge, the band trades every day at 1% cost. Widening it saves costs, so the training
    # loss falls; at lr 1e-2 the band opens within a few steps (docs/results/hedging-results.md, "Training checks").
    result = train(banks, epochs=10, init_half_width=MIN_HALF_WIDTH)
    losses = [h["train_loss"] for h in result.history[1:]]
    assert losses[-1] < losses[0]


def test_a_run_that_never_improves_returns_the_untrained_network(banks):
    # A tiny rate cannot move the network, so no epoch beats epoch 0 (a tie keeps the first): the run must return
    # its start, not its last epoch.
    result = train(banks, proportional=0.0, lr=1e-9, init_half_width=MIN_HALF_WIDTH)
    assert result.best_epoch == 0
    torch.manual_seed(42)
    untrained = BandNetwork(result.model.mean, result.model.std, 1, 8, logit(MIN_HALF_WIDTH))
    for a, b in zip(result.model.state_dict().values(), untrained.state_dict().values(), strict=True):
        assert torch.equal(a, b)


# the starting band


def test_the_tuned_start_is_the_best_constant_band_on_the_training_bank(banks):
    result = train(banks, lr=1e-9, epochs=1)
    cfg = config()
    train_bank, valid = HedgeDataset(banks[0]), HedgeDataset(banks[1])
    scores = {w: band_score(w, train_bank, cfg) for w in BAND_WIDTHS}
    assert result.init_half_width in scores and result.init_half_width > 0  # 1% cost: a band beats delta
    assert scores[result.init_half_width] == min(scores.values())  # tuned on the training bank, by the risk
    # The untrained network is that band: the same half-width on both sides, and a trade to the edge crossed with
    # its target almost there (EDGE_RHO). float32 network against the float64 reference: ~1e-6 relative on these
    # P&Ls.
    start = start_band_score(result.init_half_width, valid, cfg)
    assert result.history[0]["valid_score"] == pytest.approx(start, rel=1e-5)


def test_a_given_half_width_is_the_start(banks):
    result = train(banks, lr=1e-9, epochs=1, init_half_width=0.0625)
    assert result.init_half_width == 0.0625
    valid = HedgeDataset(banks[1])
    assert result.history[0]["valid_score"] == pytest.approx(start_band_score(0.0625, valid, config()), rel=1e-5)


# the CVaR threshold


def test_every_steps_threshold_is_its_batch_var_and_the_history_keeps_the_last(banks, monkeypatch):
    thresholds, _ = spy_on_steps(monkeypatch)
    result = train(banks)
    assert len(thresholds) == 6  # 2 steps per epoch, 3 epochs
    for pnl, w in thresholds:
        assert torch.equal(w, torch.quantile(-pnl.to(torch.float64), 0.95).to(pnl.dtype))
    for h in result.history[1:]:
        assert h["w"] == float(thresholds[2 * h["epoch"] - 1][1])
    assert math.isnan(result.history[0]["w"])


def test_the_cvar_tail_is_never_empty_when_the_loss_falls_fast(banks, monkeypatch):
    # B-043: under a heavy fee the loss fell by dollars per epoch, a learned threshold lagged above every loss,
    # the tail emptied and the gradient was exactly 0 while Adam's momentum carried the band into no-hedge.
    # A threshold taken from each batch always leaves the batch's worst path above it.
    thresholds, _ = spy_on_steps(monkeypatch)
    result = train(banks, hedging=HEAVY_FEE, init_half_width=MIN_HALF_WIDTH, lr=1e-1, epochs=5)
    assert all(int((-pnl > w).sum()) >= 1 for pnl, w in thresholds)
    assert all(h["zero_grad_steps"] == 0 for h in result.history)


@pytest.mark.parametrize("objective", ["entropic", "variance"])
def test_other_objectives_train_without_a_threshold(banks, objective):
    result = train(banks, objective=objective, epochs=1)
    assert all(math.isnan(h["w"]) and math.isnan(h["tail_never_hedged"]) for h in result.history)
    assert math.isfinite(result.history[1]["train_loss"])


def test_the_history_counts_the_tail_paths_that_never_hedged(banks):
    # A band 5 shares wide holds the starting 0 shares on every date: every tail path is unhedged. The tuned
    # band at 1% cost trades on some of them. A rate of 1e-9 keeps each band where it starts.
    never = train(banks, init_half_width=5.0, lr=1e-9, epochs=1).history[1]["tail_never_hedged"]
    tuned = train(banks, lr=1e-9, epochs=1).history[1]["tail_never_hedged"]
    assert never == 1.0 and 0 <= tuned < 1


# the steps


@pytest.mark.parametrize(("batch_size", "steps"), [(3, 2), (4, 2), (8, 1), (20, 1)])
def test_an_epoch_is_full_batches_only(banks, monkeypatch, batch_size, steps):
    # 8 scenarios: at 3 per batch the 2 left over are not a small step of their own; a batch larger than the
    # bank is one step on the whole bank
    _, batches = spy_on_steps(monkeypatch)
    train(banks, batch_size=batch_size, epochs=2)
    assert len(batches) == 2 * steps
    assert all(len(b) == min(batch_size, 8) for b in batches)


def test_the_scenarios_left_out_change_from_epoch_to_epoch(banks, monkeypatch):
    # with 3 per batch, 2 scenarios sit out each epoch; the reshuffle must change which
    _, batches = spy_on_steps(monkeypatch)
    train(banks, batch_size=3, epochs=3)
    left_out = [frozenset(range(8)) - set(batches[2 * e]) - set(batches[2 * e + 1]) for e in range(3)]
    assert all(len(out) == 2 for out in left_out) and len(set(left_out)) > 1


def test_a_step_with_a_non_finite_gradient_is_skipped_and_counted(banks, monkeypatch):
    # the 3rd step (epoch 2's first) gets a NaN P&L, so a NaN gradient: Adam must never see it, or every weight
    # turns NaN
    spy_on_steps(monkeypatch, lambda call, outcome: scaled(outcome, math.nan) if call == 2 else outcome)
    result = train(banks)
    assert [h["skipped_steps"] for h in result.history] == [0, 0, 1, 0]
    assert all(torch.isfinite(p).all() for p in result.model.parameters())
    assert all(math.isfinite(h["valid_score"]) for h in result.history)
    assert math.isfinite(result.history[2]["train_loss"])  # the mean over the epoch's kept step


def test_a_step_with_a_zero_gradient_is_counted(banks, monkeypatch):
    # a P&L that does not depend on the network (times 0) has a zero gradient: the signature of a frozen run
    spy_on_steps(monkeypatch, lambda call, outcome: scaled(outcome, 0.0) if call == 1 else outcome)
    result = train(banks)
    assert [h["zero_grad_steps"] for h in result.history] == [0, 1, 0, 0]


def test_a_gradient_spike_is_clipped_once_the_guard_has_a_median(banks, monkeypatch):
    # 2 steps per epoch, 12 epochs: by the last step the guard has 23 kept norms, past its warmup. The same run
    # with a spike on that last step (its P&L times 1e6, so a gradient 1e6 times the usual one) clips exactly
    # one step more. Every earlier step is the same in both runs.
    epochs = (GUARD_WARMUP + 4) // 2
    clean = train(banks, epochs=epochs)
    spy_on_steps(monkeypatch, lambda call, outcome: scaled(outcome, 1e6) if call == 2 * epochs - 1 else outcome)
    spiked = train(banks, epochs=epochs)
    assert spiked.history[-1]["clipped_steps"] == clean.history[-1]["clipped_steps"] + 1
    assert spiked.history[-1]["grad_norm_max"] > 1e5 * clean.history[-1]["grad_norm_max"]  # logged unclipped
    assert [h["clipped_steps"] for h in spiked.history[:-1]] == [h["clipped_steps"] for h in clean.history[:-1]]


def test_the_guard_never_clips_before_its_warmup(banks, monkeypatch):
    # a spike on the 2nd step: the guard has 1 kept norm, too few for a median, so the step is kept unclipped
    spy_on_steps(monkeypatch, lambda call, outcome: scaled(outcome, 1e6) if call == 1 else outcome)
    result = train(banks)
    assert sum(h["clipped_steps"] for h in result.history) == 0


def test_zero_gradient_steps_never_set_the_guards_cap_to_zero(banks, monkeypatch):
    # B-051: a zero-gradient step's norm went into the median's window. With more than half the window at 0 the
    # cap was 0, so the next real step was clipped to a zero gradient, and so was every step after it. Here every
    # step but the last has a zero gradient (P&L times 0), past the warmup: the last step must not be clipped.
    epochs = (GUARD_WARMUP + 4) // 2
    last = 2 * epochs - 1
    spy_on_steps(monkeypatch, lambda call, outcome: outcome if call == last else scaled(outcome, 0.0))
    result = train(banks, epochs=epochs)
    assert sum(h["zero_grad_steps"] for h in result.history) == last
    assert sum(h["clipped_steps"] for h in result.history) == 0


def test_spike_cap_is_a_multiple_of_the_median_after_the_warmup():
    assert spike_cap([]) is None
    assert spike_cap([1.0] * (GUARD_WARMUP - 1)) is None
    norms = [1.0, 2.0, 100.0] + [3.0] * (GUARD_WARMUP - 3)  # one outlier does not move the median
    assert spike_cap(norms) == GUARD_FACTOR * 3.0


def test_the_spike_cap_lets_ordinary_steps_through_and_clips_spikes():
    # In the confirmation runs an epoch's largest step reached 4.6 times the epoch's mean norm, and the median of
    # these right-skewed norms sits below the mean, so a cap at 5 medians clipped ordinary steps. From about 30
    # times the usual norm, a step raises Adam's second moment enough to slow every later step for hundreds of
    # steps (docs/results/hedging-training.md, "Stable training under a fee").
    cap = spike_cap([1.0] * GUARD_WARMUP)
    assert cap > 5.0
    assert cap <= 30.0


# the network and the checkpoint


def test_the_configs_activation_builds_the_network(banks):
    model = train(banks, activation="relu", epochs=1).model
    assert model.hparams["activation"] == "relu"
    assert isinstance(model.net[1], torch.nn.ReLU)


def test_the_checkpoint_holds_the_best_network_its_config_and_the_training_banks_settings(banks, tmp_path):
    result = train(banks, checkpoint_path=tmp_path / "policy.pth")
    loaded, extra = BandNetwork.load(tmp_path / "policy.pth")
    cfg = config()
    valid = HedgeDataset(banks[1])
    assert valid_score(loaded, valid, cfg) == pytest.approx(result.history[result.best_epoch]["valid_score"])
    assert HedgeTrainConfig.from_dict(extra["config"]) == cfg
    stored, settings = extra["bank_settings"], HedgeDataset(banks[0]).settings
    assert math.isnan(stored.pop("shift")) and math.isnan(settings.pop("shift"))  # no shift is stored as NaN
    assert stored == settings


def test_a_batch_with_no_hedge_date_is_skipped(banks, tmp_path):
    # A scenario exercised at once has no hedge date, so a batch of it alone has no gradient. The loop must step
    # over it rather than call backward on a loss without a graph.
    raw = dict(np.load(banks[0]))
    raw["tau"][0] = 0
    path = tmp_path / "hedge_train.npz"
    np.savez(path, **raw)
    result = train_hedging_model(path, banks[1], config(batch_size=1, epochs=1))
    assert math.isfinite(result.history[1]["train_loss"])


def test_a_validation_score_that_is_never_finite_is_refused(banks, tmp_path):
    # A NaN premium makes every validation P&L NaN, so no epoch can be chosen: the run must say it diverged
    # rather than return a network picked on NaN scores. The band is given, since tuning on NaN scores fails.
    raw = dict(np.load(banks[1]))
    raw["premium"][:] = np.nan
    path = tmp_path / "hedge_val.npz"
    np.savez(path, **raw)
    with pytest.raises(ValueError, match="never finite"):
        train_hedging_model(banks[0], path, config(epochs=1, init_half_width=0.05))


def test_training_refuses_banks_that_share_their_paths(banks):
    with pytest.raises(ValueError, match="share their paths"):
        train_hedging_model(banks[0], banks[0], config())


def test_the_gate_width_builds_the_network_and_a_gated_fee_run_trains(banks, tmp_path):
    result = train(banks, checkpoint_path=tmp_path / "policy.pth", hedging=HEAVY_FEE, gate_width=0.02)
    assert result.model.gate_width == 0.02
    # the checkpoint's config records the width the run trained at, though the network does not keep it
    assert HedgeTrainConfig.from_dict(BandNetwork.load(tmp_path / "policy.pth")[1]["config"]).gate_width == 0.02
    assert all(h["skipped_steps"] == 0 for h in result.history)
    assert all(math.isfinite(h["train_loss"]) for h in result.history[1:])


@pytest.mark.parametrize(
    ("hedging", "expected"),
    [
        (HEAVY_FEE, FEE_INIT_RHO),  # under a fixed fee, halfway to delta
        (HedgeSettings(fixed=0.05, kappa=0.003), FEE_INIT_RHO),  # a fee alone, with no proportional cost
        (HedgeSettings(proportional=0.01), EDGE_RHO),  # proportional costs alone: at the edge
        (HedgeSettings(), EDGE_RHO),  # no cost
    ],
)
def test_the_starting_rho_follows_the_costs(banks, hedging, expected):
    model = train(banks, hedging=hedging, epochs=1, lr=1e-9).model
    # lr of 1e-9: the trained network keeps its starting rho for every input (float32 logit, ~1e-7 relative)
    x = torch.zeros(3, len(FEATURES), dtype=torch.float64)
    rho = model.target_fraction(x, torch.zeros(3, dtype=torch.float64))
    torch.testing.assert_close(rho, torch.full((3,), expected, dtype=torch.float64), rtol=1e-5, atol=0)


# HedgeTrainConfig.from_dict


def test_from_dict_rebuilds_a_config_with_its_nested_settings():
    cfg = HedgeTrainConfig(
        hedging=HedgeSettings(rebalance_every=2, fixed=0.05, kappa=0.01), risk=RiskMeasure("entropic", lam=0.5)
    )
    assert HedgeTrainConfig.from_dict(asdict(cfg)) == cfg


# Older configs: rounds 3 to 6 store learn_target, rounds 4 to 6 init_rho, round 3 init_logit and the w_lr of
# its learned threshold, and rounds 1 to 5 rho_max. Filled in with today's defaults, a config would no longer say
# what its run trained with, so it is refused.
@pytest.mark.parametrize(
    ("added", "removed"),
    [
        ({"learn_target": True}, ["gate_width"]),  # a field missing and a setting since removed
        ({"init_rho": 0.5}, []),
        ({"init_logit": -5.0, "w_lr": 0.1}, ["init_half_width"]),
        ({"rho_max": 0.9}, []),
    ],
)
def test_from_dict_refuses_a_config_of_an_older_version(added, removed):
    values = asdict(HedgeTrainConfig(lr=3e-3)) | added
    for name in removed:
        del values[name]
    missing = sorted(removed)
    with pytest.raises(ValueError, match=re.escape(f"missing {missing}, removed {sorted(added)}")):
        HedgeTrainConfig.from_dict(values)


@pytest.mark.parametrize(
    ("part", "change", "message"),
    [
        (
            "hedging",
            {"spread": 0.01},
            "the config's hedging was saved by an older version (missing [], removed ['spread'])",
        ),
        ("risk", {"beta": 1.0}, "the config's risk was saved by an older version (missing [], removed ['beta'])"),
    ],
)
def test_from_dict_refuses_nested_settings_of_an_older_version(part, change, message):
    # a removed key would otherwise be a bare TypeError from the nested dataclass
    values = asdict(HedgeTrainConfig(lr=3e-3))
    values[part] |= change
    with pytest.raises(ValueError, match=re.escape(message)):
        HedgeTrainConfig.from_dict(values)


@pytest.mark.parametrize(("part", "name"), [("hedging", "kappa"), ("risk", "alpha")])
def test_from_dict_refuses_nested_settings_with_a_field_missing(part, name):
    # a missing key would otherwise take today's default without a word
    values = asdict(HedgeTrainConfig(lr=3e-3))
    del values[part][name]
    with pytest.raises(
        ValueError, match=re.escape(f"the config's {part} was saved by an older version (missing ['{name}']")
    ):
        HedgeTrainConfig.from_dict(values)


def test_from_dict_refuses_a_config_without_the_gate():
    # the ungated runs of round 5 stored gate_width None: the hard decision is no longer an option
    values = asdict(HedgeTrainConfig(lr=3e-3)) | {"gate_width": None}
    with pytest.raises(ValueError, match="gate_width must be positive"):
        HedgeTrainConfig.from_dict(values)


# HedgeTrainConfig


@pytest.mark.parametrize(
    ("overrides", "match"),
    [
        ({"activation": "sigmoid"}, "activation must be one of"),
        ({"batch_size": 0}, "batch_size must be >= 1"),
        ({"epochs": 0}, "epochs must be >= 1"),
        ({"depth": 0}, "depth must be >= 1"),
        ({"lr": 0.0}, "lr must be positive"),
        ({"lr": math.nan}, "lr must be positive"),
        ({"init_half_width": 0.0}, "init_half_width must be 'tuned' or in"),  # softplus never reaches 0
        ({"init_half_width": -0.1}, "init_half_width must be 'tuned' or in"),
        ({"init_half_width": math.inf}, "init_half_width must be 'tuned' or in"),
        ({"init_half_width": math.nan}, "init_half_width must be 'tuned' or in"),
        ({"init_half_width": "wide"}, "init_half_width must be 'tuned' or in"),
        # B-052: True is an int to Python, and was accepted as a 1-share band
        ({"init_half_width": True}, "init_half_width must be 'tuned' or in"),
        # past MAX_HALF_WIDTH, expm1 overflows when the width is mapped to the network's logit
        ({"init_half_width": MAX_HALF_WIDTH * 1.01}, "init_half_width must be 'tuned' or in"),
        ({"gate_width": 0.0}, "gate_width must be positive"),
        ({"gate_width": math.nan}, "gate_width must be positive"),
        ({"gate_width": None}, "gate_width must be positive"),  # the hard decision is no longer an option
    ],
)
def test_config_rejects_invalid_settings(overrides, match):
    with pytest.raises(ValueError, match=match):
        HedgeTrainConfig(**overrides)


def test_the_widest_allowed_half_width_maps_to_a_finite_logit():
    # MAX_HALF_WIDTH is the edge of the domain: it is accepted, and its logit is finite
    assert HedgeTrainConfig(init_half_width=MAX_HALF_WIDTH).init_half_width == MAX_HALF_WIDTH
    assert math.isfinite(math.log(math.expm1(MAX_HALF_WIDTH)))
