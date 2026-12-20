"""Tests for optionpricing.ml.hedging.hedge_model: the band network, its inputs and its feature statistics."""

import math

import pytest
import torch
import torch.nn.functional as F

from optionpricing.hedging.trades import Trade
from optionpricing.ml.hedging import hedge_model as hm

STRIKE = 100.0


def make_batch(n=3, n_days=4, seed=0):
    """A batch shaped like `HedgeDataset` items, with distinct seeded values so a swapped row shows."""
    g = torch.Generator().manual_seed(seed)
    spot = 80 + 40 * torch.rand(n, n_days, generator=g, dtype=torch.float64)
    return {
        "spot": spot,
        "delta": -torch.rand(n, n_days, generator=g, dtype=torch.float64),
        "gamma": 0.05 * torch.rand(n, n_days, generator=g, dtype=torch.float64),
        "boundary": 60 + 10 * torch.rand(n, n_days, generator=g, dtype=torch.float64),
        "time_left": (n_days - torch.arange(n_days, dtype=torch.float64)).expand(n, n_days) / 365,
        "sigma": 0.15 + 0.15 * torch.rand(n, generator=g, dtype=torch.float64),
        "rate": 0.02 + 0.04 * torch.rand(n, generator=g, dtype=torch.float64),
        "tau": torch.tensor([n_days - 1, 1, 0][:n] + [n_days - 1] * max(0, n - 3)),
    }


class FakeBank:
    """The part of `HedgeDataset` that `fit_feature_stats` reads: `strike`, `len` and batch indexing."""

    def __init__(self, batch, strike=STRIKE):
        self.batch, self.strike = batch, strike

    def __len__(self):
        return len(self.batch["tau"])

    def __getitem__(self, idx):
        return {k: v[idx] for k, v in self.batch.items()}


def make_network(**kwargs):
    """A network with neutral stats (mean 0, std 1), one per feature of `FEATURES`."""
    n = len(hm.FEATURES)
    return hm.BandNetwork(torch.zeros(n), torch.ones(n), **kwargs)


def one_date(n=5, delta=-0.4, seed=0):
    """One hedge date of inputs for `n` scenarios, with the given delta in its row."""
    x = torch.rand(n, len(hm.FEATURES), generator=torch.Generator().manual_seed(seed), dtype=torch.float64)
    x[:, hm.DELTA] = delta
    return x


# hedge_inputs


def test_hedge_inputs_puts_each_feature_in_its_named_row():
    batch = make_batch()
    out = hm.hedge_inputs(batch, STRIKE)
    assert out.shape == (3, len(hm.FEATURES), 4)
    row = {name: out[:, i] for i, name in enumerate(hm.FEATURES)}
    torch.testing.assert_close(row["log_moneyness"], torch.log(batch["spot"] / STRIKE))
    torch.testing.assert_close(row["time_left"], batch["time_left"])
    torch.testing.assert_close(row["sigma"], batch["sigma"][:, None].expand(3, 4))
    torch.testing.assert_close(row["rate"], batch["rate"][:, None].expand(3, 4))
    torch.testing.assert_close(row["delta"], batch["delta"])
    torch.testing.assert_close(row["gamma"], batch["gamma"])


@pytest.mark.parametrize("strike", [0.0, -1.0, math.inf, math.nan])
def test_hedge_inputs_rejects_a_strike_that_is_not_positive_and_finite(strike):
    with pytest.raises(ValueError, match="strike must be positive"):
        hm.hedge_inputs(make_batch(), strike)


# fit_feature_stats


def test_feature_stats_count_only_the_hedge_dates_before_each_tau():
    batch = make_batch()  # tau = 3, 1, 0: days 0-2 of scenario 0 and day 0 of scenario 1
    batch["spot"][2] = 1e6  # scenario 2 is exercised at once: if counted, it would wreck the mean
    mean, std = hm.fit_feature_stats(FakeBank(batch), chunk_size=2)  # 2 chunks: the sums must add up across them
    inputs = hm.hedge_inputs(batch, STRIKE)
    rows = torch.cat([inputs[0, :, :3], inputs[1, :, :1]], dim=1)  # (n_features, 4 hedge dates)
    torch.testing.assert_close(mean, rows.mean(dim=1))
    torch.testing.assert_close(std, rows.std(dim=1, correction=0))


def test_a_constant_feature_gets_std_one_so_standardizing_only_centres_it():
    batch = make_batch()
    batch["sigma"][:] = 0.2  # one volatility for every contract
    mean, std = hm.fit_feature_stats(FakeBank(batch))
    i = hm.FEATURES.index("sigma")
    assert mean[i].item() == pytest.approx(0.2) and std[i].item() == 1.0


def test_feature_stats_refuse_a_bank_with_no_hedge_date():
    batch = make_batch()
    batch["tau"][:] = 0
    with pytest.raises(ValueError, match="no hedge date"):
        hm.fit_feature_stats(FakeBank(batch))


def test_feature_stats_reject_a_chunk_size_below_one():
    with pytest.raises(ValueError, match="chunk_size"):
        hm.fit_feature_stats(FakeBank(make_batch()), chunk_size=0)


# BandNetwork


@pytest.mark.parametrize("activation", sorted(hm.ACTIVATIONS))
def test_untrained_network_is_the_delta_hedge_to_within_its_initial_half_width(activation):
    # The zero output weights cut the hidden layers off at the start, so this holds for every activation.
    torch.manual_seed(0)
    model = make_network(init_logit=-5.0, activation=activation)
    half_width = F.softplus(torch.tensor(-5.0, dtype=torch.float64))
    position = torch.tensor([-2.0, -0.4, 0.0, 1.0, -0.41], dtype=torch.float64)
    out = model(one_date(delta=-0.4), position)
    # Far from delta, the position is clamped to the band's edge on its side; inside, it is held.
    expected = torch.tensor([-0.4 - half_width, -0.4, -0.4 + half_width, -0.4 + half_width, -0.4 - half_width])
    torch.testing.assert_close(out, expected.to(torch.float64))


def test_a_position_inside_the_band_is_held_exactly_so_no_cost_is_paid():
    model = make_network(init_logit=5.0)  # half-width softplus(5) ~ 5 shares: every position below is inside
    position = torch.tensor([-1.3, -0.4, 0.0, 0.7, -0.123456789], dtype=torch.float64)
    out = model(one_date(), position)
    assert torch.equal(out, position)  # bit for bit, or hedge_pnl would charge a fixed fee on a tiny trade


def test_the_band_always_contains_delta_whatever_the_weights():
    torch.manual_seed(0)
    model = make_network(depth=2, width=8)
    for p in model.parameters():  # random output weights too, so the logits differ per input
        torch.nn.init.normal_(p, std=3.0)
    x = one_date(n=200, seed=1)
    x[:, hm.DELTA] = -torch.rand(200, generator=torch.Generator().manual_seed(2), dtype=torch.float64)
    lower, upper = model.band(x, torch.zeros(200, dtype=torch.float64))
    assert torch.all(lower <= x[:, hm.DELTA]) and torch.all(x[:, hm.DELTA] <= upper)
    assert torch.any(upper - x[:, hm.DELTA] != x[:, hm.DELTA] - lower)  # the band can be asymmetric


def test_a_clamped_position_carries_a_gradient_to_the_network():
    # Training learns only through the edges: a held position does not depend on the weights.
    model = make_network()
    position = torch.full((5,), 0.5, dtype=torch.float64)  # above every band: clamped to the upper edge
    model(one_date(), position).sum().backward()
    assert model.net[-1].bias.grad[1] != 0  # the upper logit
    assert model.net[-1].bias.grad[0] == 0  # the lower edge played no part


def test_the_network_standardizes_its_inputs_with_the_stored_stats():
    # A network whose stats match a shift of the inputs gives the same band as one fed the unshifted inputs.
    torch.manual_seed(0)
    plain = make_network(depth=1, width=4)
    torch.nn.init.normal_(plain.net[-1].weight)
    shift, scale = torch.arange(6.0), torch.arange(1.0, 7.0)
    shifted = hm.BandNetwork(shift, scale, depth=1, width=4)
    shifted.net.load_state_dict(plain.net.state_dict())
    x, position = one_date(), torch.zeros(5, dtype=torch.float64)
    x_shifted = x * scale.double() + shift.double()
    x_shifted[:, hm.DELTA] = x[:, hm.DELTA]  # the band is centred on the raw delta, so keep it the same...
    plain_x = x.clone()
    plain_x[:, hm.DELTA] = (x[:, hm.DELTA] - shift[hm.DELTA]) / scale[hm.DELTA]  # ...and give plain its standard
    lower_p, upper_p = plain.band(plain_x, position)
    lower_s, upper_s = shifted.band(x_shifted, position)
    # same logits, so the same half-widths around each one's delta (float32 network: ~1e-6 relative)
    torch.testing.assert_close(upper_s - x_shifted[:, hm.DELTA], upper_p - plain_x[:, hm.DELTA], rtol=1e-5, atol=1e-6)
    torch.testing.assert_close(x_shifted[:, hm.DELTA] - lower_s, plain_x[:, hm.DELTA] - lower_p, rtol=1e-5, atol=1e-6)


def test_save_and_load_give_the_same_policy_and_extras(tmp_path):
    torch.manual_seed(0)
    model = hm.BandNetwork(
        torch.arange(6.0), torch.arange(1.0, 7.0), depth=2, width=8, init_logit=-3.0, activation="tanh"
    )
    for p in model.net.parameters():
        torch.nn.init.normal_(p)
    model.save(tmp_path / "p.pth", config={"lr": 1e-3}, bank_settings={"seed": 1, "range": (0.1, 0.2)})
    loaded, extra = hm.BandNetwork.load(tmp_path / "p.pth")
    x = torch.rand(4, 6, dtype=torch.float64, generator=torch.Generator().manual_seed(3))
    position = torch.zeros(4, dtype=torch.float64)
    torch.testing.assert_close(loaded(x, position), model(x, position), rtol=0, atol=0)
    assert loaded.hparams == model.hparams
    torch.testing.assert_close(loaded.mean, model.mean, rtol=0, atol=0)  # the stats are saved, not refit
    assert isinstance(loaded.net[1], torch.nn.Tanh)  # the activation is rebuilt, not just recorded
    assert extra == {"config": {"lr": 1e-3}, "bank_settings": {"seed": 1, "range": (0.1, 0.2)}}


def test_load_refuses_a_file_that_is_not_a_hedge_policy(tmp_path):
    torch.save({"state_dict": {}}, tmp_path / "other.pth")
    with pytest.raises(ValueError, match="not a hedge policy"):
        hm.BandNetwork.load(tmp_path / "other.pth")


@pytest.mark.parametrize(
    ("mean", "std", "kwargs", "match"),
    [
        (torch.zeros(6), torch.ones(5), {}, "one entry per feature"),
        (torch.zeros(4), torch.ones(4), {}, "one entry per feature"),  # too short to hold the delta row
        # 7 was the boundary distance, an input since removed
        (torch.zeros(7), torch.ones(7), {}, "one entry per feature"),
        (torch.zeros(6), torch.zeros(6), {}, "std must be > 0"),
        (torch.zeros(6), torch.ones(6), {"depth": 0}, "depth and width"),
        (torch.zeros(6), torch.ones(6), {"width": 0}, "depth and width"),
        (torch.zeros(6), torch.ones(6), {"init_logit": math.inf}, "init_logit"),
        (torch.zeros(6), torch.ones(6), {"activation": "sigmoid"}, "activation must be one of"),
        (torch.zeros(6), torch.ones(6), {"init_rho": 0.9}, "init_rho"),  # the cap itself is out of a sigmoid's reach
        (torch.zeros(6), torch.ones(6), {"init_rho": 0.0}, "init_rho"),
        (torch.zeros(6), torch.ones(6), {"gate_width": 0.0}, "gate_width"),
        (torch.zeros(6), torch.ones(6), {"gate_width": math.nan}, "gate_width"),
    ],
)
def test_band_network_rejects_invalid_arguments(mean, std, kwargs, match):
    with pytest.raises(ValueError, match=match):
        hm.BandNetwork(mean, std, **kwargs)


def test_band_rejects_inputs_with_the_wrong_number_of_features():
    model, x = make_network(), one_date()
    with pytest.raises(ValueError, match=r"\(nb_scenarios, 6\)"):
        model(torch.cat([x, x[:, :1]], dim=1), torch.zeros(5, dtype=torch.float64))  # a 7th row


# BandNetwork with learn_target


def logit_of_half_width(h):
    """The pre-softplus logit whose half-width is `h` shares: softplus(log(expm1(h))) = h."""
    return math.log(math.expm1(h))


def target_network(lower_half=0.05, upper_half=0.07, c=0.0):
    """A `learn_target` network whose outputs are set by its output bias alone (zero weights), the same for
    every input: half-widths `lower_half` and `upper_half`, and target logit `c`."""
    model = make_network(learn_target=True)
    with torch.no_grad():
        model.net[-1].bias.copy_(torch.tensor([logit_of_half_width(lower_half), logit_of_half_width(upper_half), c]))
    return model


def test_a_position_that_leaves_the_band_goes_a_fraction_rho_of_the_way_from_the_edge_to_delta():
    # Delta -0.40, band [-0.45, -0.33], c = 0 so rho = 0.9 * 0.5 = 0.45.
    model = target_network(c=0.0)
    position = torch.tensor([-0.52, -0.25, -0.41], dtype=torch.float64)
    out = model(one_date(n=3, delta=-0.4), position)
    below = -0.45 + 0.45 * (-0.40 + 0.45)  # from the lower edge, 45% of its 0.05 to delta
    above = -0.33 + 0.45 * (-0.40 + 0.33)  # from the upper edge, 45% of its 0.07 to delta
    # float32 network: the half-widths come back to ~1e-7
    torch.testing.assert_close(out[:2], torch.tensor([below, above], dtype=torch.float64), rtol=0, atol=1e-6)
    assert out[2] == position[2]  # inside the band: held bit for bit, so no fee on a tiny trade


def test_rho_stays_in_zero_to_the_cap_whatever_the_target_logit():
    x, position = one_date(n=1), torch.zeros(1, dtype=torch.float64)
    rho = {c: target_network(c=c).target_fraction(x, position).item() for c in (-50.0, 0.0, 50.0)}
    assert rho[-50.0] == pytest.approx(0.0, abs=1e-12)
    assert rho[0.0] == pytest.approx(hm.RHO_MAX / 2)
    assert rho[50.0] == pytest.approx(hm.RHO_MAX)  # sigmoid(50) rounds to 1: the cap, never delta itself


def test_the_crossed_edge_still_moves_the_target_by_one_minus_rho_at_the_cap():
    # The edges learn only through the target, which moves by (1 - rho) times the edge's move. At the cap that is
    # 0.1, not 0: checked by a central finite difference on the lower logit, against the closed form
    # d target / d logit = -(1 - rho) * sigmoid(logit) (softplus' = sigmoid).
    model = target_network(c=50.0)  # rho = RHO_MAX
    x, position = one_date(n=1, delta=-0.4), torch.tensor([-0.9], dtype=torch.float64)  # below the band
    bias, eps = model.net[-1].bias, 1e-2

    def out_at(shift):
        with torch.no_grad():
            bias[0] += shift
            value = model(x, position).item()
            bias[0] -= shift
        return value

    finite_difference = (out_at(eps) - out_at(-eps)) / (2 * eps)
    logit = logit_of_half_width(0.05)
    expected = -(1 - hm.RHO_MAX) * torch.sigmoid(torch.tensor(logit)).item()
    # float32 outputs: a ~1e-7 error over 2 eps = 2e-2 gives ~1e-5, against a slope of ~5e-3
    assert finite_difference == pytest.approx(expected, rel=1e-2)


def test_only_a_trade_carries_a_gradient_to_the_target_logit():
    model = target_network()
    x = one_date(n=2, delta=-0.4)
    model(x, torch.tensor([-0.41, -0.38], dtype=torch.float64)).sum().backward()  # both inside: held
    assert model.net[-1].bias.grad[2] == 0
    model.zero_grad()
    model(x, torch.tensor([-0.9, -0.38], dtype=torch.float64)).sum().backward()  # the first one trades
    assert model.net[-1].bias.grad[2] > 0  # a larger rho moves it up toward delta


def test_untrained_target_network_trades_almost_to_the_edge():
    # The target logit starts at TARGET_LOGIT, so rho = 0.9 sigmoid(-5) = 0.006: the plain band to ~0.6% of its
    # half-width, and so the delta hedge to within it.
    plain, target = make_network(), make_network(learn_target=True)
    x, position = one_date(delta=-0.4), torch.tensor([-2.0, -0.4, 0.0, 1.0, -0.41], dtype=torch.float64)
    rho = target.target_fraction(x, position)
    torch.testing.assert_close(rho, torch.full((5,), hm.RHO_MAX * torch.sigmoid(torch.tensor(-5.0)).item()).double())
    edge = plain(x, position)
    torch.testing.assert_close(target(x, position), edge + rho * (-0.4 - edge))


def test_a_plain_network_has_two_outputs_and_a_zero_rho():
    model = make_network()
    assert model.net[-1].out_features == 2 and not model.learn_target
    assert torch.equal(model.target_fraction(one_date(), torch.zeros(5)), torch.zeros(5, dtype=torch.float64))


def test_save_and_load_keep_the_target_output(tmp_path):
    model = target_network(c=1.3)
    model.save(tmp_path / "p.pth")
    loaded, _ = hm.BandNetwork.load(tmp_path / "p.pth")
    x, position = one_date(n=3), torch.tensor([-0.9, 0.0, -0.4], dtype=torch.float64)
    assert loaded.learn_target
    torch.testing.assert_close(loaded(x, position), model(x, position), rtol=0, atol=0)


def test_a_network_saved_before_learn_target_existed_loads_as_a_plain_band(tmp_path):
    # Older checkpoints have no learn_target in their hparams: they must load with the two-output layer they hold.
    model = make_network()
    model.save(tmp_path / "old.pth")
    checkpoint = torch.load(tmp_path / "old.pth", weights_only=True)
    del checkpoint["hparams"]["learn_target"]
    torch.save(checkpoint, tmp_path / "old.pth")
    loaded, _ = hm.BandNetwork.load(tmp_path / "old.pth")
    assert not loaded.learn_target
    x, position = one_date(), torch.tensor([-2.0, -0.4, 0.0, 1.0, -0.41], dtype=torch.float64)
    torch.testing.assert_close(loaded(x, position), model(x, position), rtol=0, atol=0)


def test_a_network_saved_before_the_gate_existed_loads_with_no_gate(tmp_path):
    model = target_network(c=1.3)
    model.save(tmp_path / "old.pth")
    checkpoint = torch.load(tmp_path / "old.pth", weights_only=True)
    for key in ("init_rho", "gate_width"):
        del checkpoint["hparams"][key]
    torch.save(checkpoint, tmp_path / "old.pth")
    loaded, _ = hm.BandNetwork.load(tmp_path / "old.pth")
    assert loaded.gate_width is None
    x, position = one_date(n=3), torch.tensor([-0.9, 0.0, -0.4], dtype=torch.float64)
    torch.testing.assert_close(loaded(x, position), model(x, position), rtol=0, atol=0)


def resaved(model, tmp_path, n_features=None, **hparams):
    """Save `model`, then rewrite its checkpoint as an older code would have saved it: another feature count, or
    extra hparams. Returns the path."""
    path = tmp_path / "old.pth"
    model.save(path)
    checkpoint = torch.load(path, weights_only=True)
    checkpoint["hparams"] |= hparams
    if n_features is not None:
        checkpoint["n_features"] = n_features
    torch.save(checkpoint, path)
    return path


def test_a_network_saved_with_the_cap_as_a_setting_loads_unchanged_at_that_cap(tmp_path):
    # rounds 3 to 5 stored rho_max = 0.9 in their hparams: they must keep loading, with the same positions
    model = target_network(c=1.3)
    loaded, _ = hm.BandNetwork.load(resaved(model, tmp_path, rho_max=hm.RHO_MAX))
    x, position = one_date(n=3), torch.tensor([-0.9, 0.0, -0.4], dtype=torch.float64)
    torch.testing.assert_close(loaded(x, position), model(x, position), rtol=0, atol=0)


def test_a_network_trained_at_another_cap_is_refused(tmp_path):
    # loaded at RHO_MAX it would trade to another target than it was trained for, without a word
    with pytest.raises(ValueError, match="cap on rho of 1.0"):
        hm.BandNetwork.load(resaved(target_network(), tmp_path, rho_max=1.0))


def test_a_network_that_reads_the_boundary_distance_is_refused(tmp_path):
    # the 7th feature no longer exists, so such a network cannot be fed: say why rather than fail on a shape
    with pytest.raises(ValueError, match="boundary distance"):
        hm.BandNetwork.load(resaved(make_network(), tmp_path, n_features=7))


# the starting rho and the gate


@pytest.mark.parametrize("init_rho", [0.5, 0.85, 0.006])
def test_init_rho_is_the_untrained_rho_for_every_input(init_rho):
    model = make_network(learn_target=True, init_rho=init_rho)
    x, position = one_date(n=4), torch.tensor([-2.0, -0.4, 0.0, 1.0], dtype=torch.float64)
    # float32 network: its logit is exact to ~1e-7
    torch.testing.assert_close(
        model.target_fraction(x, position), torch.full((4,), init_rho, dtype=torch.float64), rtol=1e-6, atol=0
    )


def test_the_gate_returns_a_trade_with_the_same_positions():
    plain, gated = target_network(c=0.3), target_network(c=0.3)
    gated.gate_width = 0.01
    x, position = one_date(n=4), torch.tensor([-0.9, 0.0, -0.4, -0.449], dtype=torch.float64)
    trade = gated(x, position)
    assert isinstance(trade, Trade)
    assert torch.equal(trade.position, plain(x, position))
    assert trade.indicator.tolist() == [1.0, 1.0, 0.0, 0.0]


def test_with_the_gate_a_held_position_near_an_edge_sends_gradient_to_the_band():
    # Without the gate a held position has no gradient at all (test above). With it, the edges learn from the
    # chance of a trade: a wider lower band means fewer trades.
    model = target_network()
    model.gate_width = 0.01
    x = one_date(n=1, delta=-0.4)
    model(x, torch.tensor([-0.445], dtype=torch.float64)).indicator.sum().backward()  # 0.005 inside the edge
    grad = model.net[-1].bias.grad
    assert grad[0] < 0  # a larger lower half-width moves the edge away: fewer trades
    assert grad[1] == 0  # the upper edge is far: max() picks the lower side


def test_a_held_position_passes_its_gradient_on_unchanged_even_when_the_band_reads_it():
    # B-050: the network reads the held position, so its edges moved with it, and through the gate's slope each
    # held date multiplied the gradient on the position by a factor away from 1. Over hundreds of dates a fee run
    # reached norms of 1e33, then inf. The position is now read without a gradient: after 300 held dates the
    # first position's gradient is exactly 1, however strongly the band reacts to the position.
    torch.manual_seed(0)
    model = make_network(learn_target=True, init_rho=0.5, gate_width=0.1, init_logit=math.log(math.expm1(0.1)))
    with torch.no_grad():
        model.net[0].weight[:, -1] = 5.0  # every hidden unit reads the position strongly
        model.net[-1].weight.normal_(0, 0.2, generator=torch.Generator().manual_seed(1))
    x = one_date(n=1, delta=-0.4)
    start = torch.tensor([-0.42], dtype=torch.float64, requires_grad=True)
    position = start
    for _ in range(300):
        trade = model(x, position)
        assert trade.indicator.item() == 0  # held every date
        position = trade.position
    position.sum().backward()
    assert start.grad.item() == 1.0


def test_a_trade_cuts_the_gradient_on_the_held_position_but_still_trains_the_band():
    # The other half of B-050's fix: on a trade the new position is the network's target, which does not depend on
    # the position held, so the slope is exactly 0. The training gradient is then a truncated one (it ignores how
    # the edges react to the position), but the band and the target still get a finite, nonzero gradient.
    torch.manual_seed(0)
    model = make_network(learn_target=True, init_rho=0.5, gate_width=0.1, init_logit=math.log(math.expm1(0.1)))
    x = one_date(n=1, delta=-0.4)
    start = torch.tensor([0.3], dtype=torch.float64, requires_grad=True)  # far above the band around -0.4
    trade = model(x, start)
    assert trade.indicator.item() == 1  # a trade
    trade.position.sum().backward()
    assert start.grad.item() == 0.0
    grads = torch.cat([p.grad.flatten() for p in model.parameters() if p.grad is not None])
    assert torch.isfinite(grads).all() and grads.abs().sum() > 0


def test_the_gate_width_setter_validates_and_the_width_is_not_saved(tmp_path):
    # the width is a training setting: a loaded network books positions as a bare policy, with no gate
    model = target_network()
    with pytest.raises(ValueError, match="gate_width"):
        model.gate_width = -1.0
    model.gate_width = 0.02
    model.save(tmp_path / "g.pth")
    loaded = hm.BandNetwork.load(tmp_path / "g.pth")[0]
    assert loaded.gate_width is None and model.gate_width == 0.02  # saving leaves the live network's width alone
    x, position = one_date(n=3), torch.tensor([-0.9, 0.0, -0.4], dtype=torch.float64)
    assert torch.equal(loaded(x, position), model(x, position).position)


# network_hedger


def test_network_hedger_pairs_the_network_with_its_features():
    batch, model = make_batch(), make_network()
    hedger = hm.network_hedger(model)
    torch.testing.assert_close(hedger.features(batch, STRIKE), hm.hedge_inputs(batch, STRIKE))
    assert hedger.policy is model
