"""Tests for optionpricing.hedging.pnl: the terminal P&L of a hedged short put."""

import math
from dataclasses import fields

import numpy as np
import pytest
import torch

from optionpricing.hedging.pnl import HedgeOutcome, HedgeSettings, hedge_pnl
from optionpricing.hedging.settlement import cash_settlement, physical_settlement
from optionpricing.hedging.simulator import DAYS_PER_YEAR, simulate_scenarios
from optionpricing.hedging.trades import Trade, band_trade
from optionpricing.pricing.european.black_scholes import black_scholes_delta, black_scholes_price

STRIKE = 100.0
# 1% proportional, a 5-cent fee, kappa of 0.01 shares: the setting of docs/results/hedging-training.md.
COSTS = {"proportional": 0.01, "fixed": 0.05, "kappa": 0.01}


def hedge(policy, *args, **kwargs):
    """`hedge_pnl`, with the fields of `HedgeSettings` given as keywords beside the scenarios."""
    settings = {f.name: kwargs.pop(f.name) for f in fields(HedgeSettings) if f.name in kwargs}
    return hedge_pnl(policy, *args, **kwargs, settings=HedgeSettings(**settings))


def no_hedge(inputs, position):
    return torch.zeros_like(position)


def linear_policy(inputs, position):
    """A policy that uses both its inputs and the position it holds, so the order of calls matters."""
    return -0.5 + 0.1 * inputs[:, 0] - 0.3 * position


def random_paths(n=6, n_days=9, seed=0):
    """Positive prices around the strike, with NaN after each path's tau, as the scenario bank stores them."""
    rng = np.random.default_rng(seed)
    spot = STRIKE * np.exp(np.cumsum(rng.normal(0, 0.05, size=(n, n_days)), axis=1))
    tau = rng.integers(1, n_days, size=n)
    tau[0] = n_days - 1  # one path lives to the last day
    spot[np.arange(n_days) > tau[:, None]] = np.nan
    inputs = rng.normal(size=(n, 2, n_days))
    inputs[np.broadcast_to(np.arange(n_days) > tau[:, None, None], inputs.shape)] = np.nan
    premium = rng.uniform(2, 6, size=n)
    rate = rng.uniform(0.0, 0.1, size=n)
    return {
        "inputs": torch.tensor(inputs),
        "spot": torch.tensor(spot),
        "tau": torch.tensor(tau),
        "premium": torch.tensor(premium),
        "strike": STRIKE,
        "rate": torch.tensor(rate),
    }


def step_by_step_pnl(policy, data, rebalance_every, settle, costs):
    """Independent reference: a cash account that earns r day by day, booked in dollars and discounted at the end.

    Path by path in plain floats: the premium goes into cash, each trade is paid from cash with its cost, cash
    grows by e^{r / 365} every day, and at tau the shares are worth `position * S_tau` and settlement is paid.
    """
    out = []
    for i in range(len(data["tau"])):
        tau, r = int(data["tau"][i]), float(data["rate"][i])
        spot = data["spot"][i].tolist()
        cash, position = float(data["premium"][i]), 0.0
        for day in range(tau):
            if day % rebalance_every == 0:
                new = float(policy(data["inputs"][i : i + 1, :, day], torch.tensor([position], dtype=torch.float64)))
                cost = costs["proportional"] * abs(new - position) * spot[day]
                cost += costs["fixed"] * (new != position)
                cash -= (new - position) * spot[day] + cost
                position = new
            cash *= math.exp(r / DAYS_PER_YEAR)
        wealth = cash + position * spot[tau] - float(settle(spot[tau], position, STRIKE, **costs))
        out.append(math.exp(-r * tau / DAYS_PER_YEAR) * wealth)
    return torch.tensor(out, dtype=torch.float64)


# closed forms and the independent reference


def test_no_hedge_gives_premium_minus_discounted_payoff():
    data = random_paths(n=50, seed=1)
    out = hedge(no_hedge, **data, **COSTS)
    tau = data["tau"]
    spot_tau = data["spot"][torch.arange(50), tau]
    expected = data["premium"] - torch.exp(-data["rate"] * tau / DAYS_PER_YEAR) * (STRIKE - spot_tau).clamp(min=0)
    torch.testing.assert_close(out.pnl, expected)
    assert torch.all(out.costs == 0)  # nothing traded, nothing to close


@pytest.mark.parametrize("settlement", [cash_settlement, physical_settlement])
@pytest.mark.parametrize("rebalance_every", [1, 2, 3])
def test_matches_a_cash_account_booked_step_by_step(settlement, rebalance_every):
    # rebalance_every 2 and 3 leave some tau between hedge dates, so the last interval is cut short at tau
    data = random_paths(seed=2)
    out = hedge(linear_policy, **data, rebalance_every=rebalance_every, settlement=settlement, **COSTS)
    expected = step_by_step_pnl(linear_policy, data, rebalance_every, settlement, COSTS)
    torch.testing.assert_close(out.pnl, expected, rtol=0, atol=1e-10)


def test_position_chosen_at_a_date_earns_from_that_date():
    # B-037: the legacy env let the position chosen at t earn only from t + 1. Here one share bought on day 0 and
    # sold on day 1 must earn exactly S~_1 - S~_0.
    spot = torch.tensor([[100.0, 103.0, 101.0, 104.0]], dtype=torch.float64)
    inputs = torch.tensor([[[1.0, 0.0, 0.0, 0.0]]], dtype=torch.float64)
    r = 0.05
    out = hedge(lambda x, p: x[:, 0], inputs, spot, torch.tensor([3]), 2.0, STRIKE, r)
    discount = torch.exp(-r * torch.arange(4, dtype=torch.float64) / DAYS_PER_YEAR)
    torch.testing.assert_close(out.pnl, 2.0 + discount[1:2] * 103.0 - 100.0)  # out of the money at tau: no payoff
    torch.testing.assert_close(out.positions, torch.tensor([[1.0, 0.0, 0.0]], dtype=torch.float64))


def test_daily_black_scholes_delta_hedge_of_a_european_put_shrinks_like_sqrt_dt():
    # Financed Black-Scholes delta, no costs, sigma 20%, r 5%, T one year, at the money. B-038 measured std P&L / K
    # = 0.0035 for the call; the put's error is the same path by path (parity: the difference is a static hedge).
    sigma, r, days = 0.2, 0.05, DAYS_PER_YEAR
    bank = simulate_scenarios(1, 4000, 7, (days, days), (sigma, sigma), (r, r), (1.0, 1.0), STRIKE)
    spot = bank.spot
    time_left = (days - np.arange(days + 1)) / DAYS_PER_YEAR
    delta = np.zeros_like(spot)  # the last day is never a hedge date, its value is unused
    delta[:, :-1] = black_scholes_delta(spot[:, :-1], STRIKE, time_left[:-1], r, sigma, option_type="put")
    premium = black_scholes_price(STRIKE, STRIKE, 1.0, r, sigma, option_type="put")
    args = (torch.tensor(delta[:, None, :]), torch.tensor(spot), torch.full((4000,), days), premium, STRIKE, r)
    daily = hedge(lambda x, p: x[:, 0], *args).pnl / STRIKE
    weekly4 = hedge(lambda x, p: x[:, 0], *args, rebalance_every=4).pnl / STRIKE

    # 4,000 paths: the std is estimated to about 1.5% (fat-tailed P&L), the mean to std / sqrt(4000) ~ 6e-5.
    assert daily.std().item() == pytest.approx(0.0035, rel=0.08)
    assert abs(daily.mean().item()) < 4 * daily.std().item() / math.sqrt(4000)
    # The hedging error scales like sqrt(dt): rebalancing every 4 days doubles it. The two estimates share their
    # paths, so their ratio is tighter than either std; 7% leaves room for the first-order sqrt(dt) law.
    assert (weekly4.std() / daily.std()).item() == pytest.approx(2.0, rel=0.07)


# costs, positions and paths that have ended


def test_costs_are_what_the_costless_pnl_loses():
    data = random_paths(seed=3)
    free = hedge(linear_policy, **data, rebalance_every=2)
    costly = hedge(linear_policy, **data, rebalance_every=2, **COSTS)
    torch.testing.assert_close(free.pnl - costly.pnl, costly.costs)
    assert torch.all(free.costs == 0) and torch.any(costly.costs > 0)


def test_numpy_integer_rebalance_every_matches_a_python_int():
    # a sweep over np.arange passes numpy integers
    data = random_paths(seed=11)
    torch.testing.assert_close(
        hedge(linear_policy, **data, rebalance_every=np.int64(2)).pnl,
        hedge(linear_policy, **data, rebalance_every=2).pnl,
    )


def test_per_scenario_strike_and_rate_match_scenario_by_scenario_runs():
    # one strike and one rate per scenario must be applied to that scenario, not mixed across the batch
    data = random_paths(seed=12)
    data["strike"] = torch.linspace(95.0, 105.0, 6, dtype=torch.float64)
    batch = hedge(linear_policy, **data, **COSTS).pnl
    for i in range(6):
        single = {key: value[i : i + 1] for key, value in data.items()}
        alone = hedge(linear_policy, **single, **COSTS).pnl
        torch.testing.assert_close(batch[i : i + 1], alone)


def test_cash_and_physical_agree_without_costs():
    data = random_paths(seed=4)
    cash = hedge(linear_policy, **data, settlement=cash_settlement)
    physical = hedge(linear_policy, **data, settlement=physical_settlement)
    torch.testing.assert_close(cash.pnl, physical.pnl)


def test_ended_paths_keep_their_position_and_trade_nothing():
    data = random_paths(seed=5)
    calls = []

    def growing(inputs, position):
        calls.append(len(calls))
        return position + 1.0  # trades on every call, so a frozen path shows

    out = hedge(growing, **data, **COSTS)
    n_dates = int(data["tau"].max())
    assert len(calls) == n_dates == out.positions.shape[1]
    for i, tau in enumerate(data["tau"].tolist()):
        expected = torch.minimum(torch.arange(1, n_dates + 1), torch.tensor(tau)).to(torch.float64)
        torch.testing.assert_close(out.positions[i], expected)


def test_exercise_on_day_zero_settles_with_no_hedge():
    data = random_paths(n=3, seed=6)
    data["tau"] = torch.zeros(3, dtype=torch.long)

    def never_called(inputs, position):
        raise AssertionError("no hedge date before tau = 0")

    out = hedge(never_called, **data, **COSTS)
    expected = data["premium"] - (STRIKE - data["spot"][:, 0]).clamp(min=0)
    torch.testing.assert_close(out.pnl, expected)
    assert out.positions.shape == (3, 0)


# gradients


def test_gradient_matches_a_finite_difference():
    data = random_paths(seed=7)
    costs = {"proportional": 0.01}  # the fixed fee's gradient is a straight-through surrogate, not the true slope
    weight = torch.tensor([0.3, -0.2], dtype=torch.float64, requires_grad=True)

    def total(w):
        return hedge(lambda x, p: -0.4 + x @ w - 0.2 * p, **data, rebalance_every=2, **costs).pnl.sum()

    total(weight).backward()
    h = 1e-6
    for i in range(2):
        step = torch.zeros(2, dtype=torch.float64)
        step[i] = h
        with torch.no_grad():
            numeric = (total(weight + step) - total(weight - step)) / (2 * h)
        # central difference, error O(h^2) on a function smooth away from zero trades
        assert weight.grad[i].item() == pytest.approx(numeric.item(), rel=1e-6)


def test_nan_features_after_tau_leave_the_gradient_finite():
    # Features past tau are NaN. Fed to the policy, they would give NaN gradients even though their output is
    # discarded (0 * NaN = NaN in the backward pass), so they must be replaced before the policy sees them.
    data = random_paths(seed=8)
    weight = torch.tensor([0.3, -0.2], dtype=torch.float64, requires_grad=True)
    out = hedge(lambda x, p: x @ weight, **data, **COSTS)
    out.pnl.sum().backward()
    assert torch.isfinite(out.pnl).all() and torch.isfinite(weight.grad).all()


def test_a_settlement_of_the_callers_is_booked():
    # A settlement that charges 1 dollar plus 0.5 of costs at tau: the P&L falls by both, discounted, and only the
    # 0.5 is reported as a cost. Unhedged, so nothing else enters.
    def flat_charge(spot, position, strike, proportional=0.0, fixed=0.0, kappa=None):
        return torch.full_like(spot, 1.0 + 10 * fixed)

    data = random_paths(seed=12)
    out = hedge(no_hedge, **data, settlement=flat_charge, fixed=0.05, kappa=0.01)
    discount = torch.exp(-data["rate"] * data["tau"] / DAYS_PER_YEAR)
    torch.testing.assert_close(out.pnl, data["premium"] - 1.5 * discount)
    torch.testing.assert_close(out.costs, 0.5 * discount)


# invalid input


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"settlement": "cash"}, "settlement must be a function"),
        ({"rebalance_every": 0}, "rebalance_every must be an integer >= 1"),
        ({"rebalance_every": 1.0}, "rebalance_every must be an integer >= 1"),
        ({"rebalance_every": True}, "rebalance_every must be an integer >= 1"),
        ({"tau": torch.full((6,), 9)}, r"tau must be in \[0, 8\]"),
        ({"tau": torch.full((6,), -1)}, r"tau must be in \[0, 8\]"),
        ({"tau": torch.full((6,), 2.0)}, "tau must be an int tensor"),
        ({"tau": torch.full((5,), 2)}, "tau must be an int tensor of shape"),
        ({"inputs": torch.zeros(6, 2, 8)}, "inputs must have shape"),
        ({"spot": torch.zeros(9)}, "spot must have shape"),
        ({"proportional": -0.1}, "proportional must be finite and >= 0"),
        ({"premium": torch.ones(2)}, r"premium must be a scalar or of shape \(6,\), got \(2,\)"),
        ({"rate": torch.ones(6, 1)}, r"rate must be a scalar or of shape \(6,\), got \(6, 1\)"),
        ({"strike": torch.full((7,), 100.0)}, r"strike must be a scalar or of shape \(6,\), got \(7,\)"),
    ],
)
def test_invalid_input_raises(change, message):
    data = random_paths(seed=9)
    data.update(change)
    with pytest.raises(ValueError, match=message):
        hedge(linear_policy, **data)


def test_policy_returning_the_wrong_shape_raises():
    with pytest.raises(ValueError, match=r"policy must return a tensor of shape \(6,\)"):
        hedge(lambda x, p: x, **random_paths(seed=10))


@pytest.mark.parametrize(
    ("reshape", "got"),
    [(torch.sum, r"\(\)"), (lambda z: z[:, None], r"\(6, 1\)"), (lambda z: z.tolist(), "list")],
    ids=["one number", "a column", "not a tensor"],
)
@pytest.mark.parametrize("with_costs", [True, False])
def test_a_settlement_returning_the_wrong_shape_raises(reshape, got, with_costs):
    # One number would be charged to every scenario, and a column would turn the P&L into a (6, 6) matrix. The
    # settlement is called with and without the cost arguments, and only one of the two calls is wrong here.
    def settlement(spot, position, strike, *costs):
        settled = cash_settlement(spot, position, strike, *costs)
        return reshape(settled) if bool(costs) == with_costs else settled

    with pytest.raises(ValueError, match=rf"settlement must return a tensor of shape \(6,\), got {got}"):
        hedge(linear_policy, **random_paths(seed=11), settlement=settlement)


# HedgeSettings


@pytest.mark.parametrize(
    ("overrides", "match"),
    [
        ({"settlement": "cash"}, "settlement must be a function"),
        ({"rebalance_every": 0}, "rebalance_every must be an integer >= 1"),
        ({"rebalance_every": 2.5}, "rebalance_every must be an integer >= 1"),
        ({"rebalance_every": True}, "rebalance_every must be an integer >= 1"),
        ({"proportional": -0.01}, "proportional must be finite and >= 0"),
        ({"fixed": 0.05, "kappa": None}, "kappa is needed"),
        ({"fixed": 0.05, "kappa": 0.0}, "kappa must be positive"),
    ],
)
def test_hedge_settings_reject_invalid_values(overrides, match):
    with pytest.raises(ValueError, match=match):
        HedgeSettings(**overrides)


def test_kappa_shapes_the_closing_trades_gradient_and_no_pnl():
    # A gated band's trades take their gradient from the gate, so kappa is left with the settlement's closing trade:
    # -delta shares, whose fee f 1[x != 0] has the backward slope f e^{-|x| / kappa} / kappa in |x|.
    fee, held = 0.05, 0.01
    spot = torch.full((1, 2), STRIKE, dtype=torch.float64)  # flat at the strike: no gain and no payoff
    args = (torch.zeros(1, 1, 2, dtype=torch.float64), spot, torch.tensor([1]), 0.0, STRIKE, 0.0)

    def booked(kappa):
        position = torch.tensor([held], dtype=torch.float64, requires_grad=True)
        planned, made = torch.full((1,), held, dtype=torch.float64), torch.ones(1, dtype=torch.float64)
        out = hedge(lambda x, p: Trade(position, planned, made), *args, fixed=fee, kappa=kappa)
        out.costs.sum().backward()
        return out.pnl.item(), position.grad.item()

    for kappa in (0.003, 0.01):
        pnl, slope = booked(kappa)
        assert pnl == pytest.approx(-2 * fee, rel=1e-12)  # the opening and the closing trade, whatever kappa
        assert slope == pytest.approx(fee * math.exp(-held / kappa) / kappa, rel=1e-12)


# HedgeOutcome.nb_trades


def test_nb_trades_counts_the_dates_where_the_position_changed():
    # Scenario 0 trades in, holds, then trades: 2. Scenario 1 never leaves 0 shares: 0. Scenario 2 trades on its
    # first date, then repeats its position after its tau: 1.
    positions = torch.tensor([[-0.5, -0.5, -0.3], [0.0, 0.0, 0.0], [-0.2, -0.2, -0.2]], dtype=torch.float64)
    outcome = HedgeOutcome(pnl=torch.zeros(3), costs=torch.zeros(3), positions=positions)
    assert outcome.nb_trades.tolist() == [2, 0, 1]


def test_nb_trades_of_a_hedge_with_no_date_is_zero():
    outcome = HedgeOutcome(pnl=torch.zeros(2), costs=torch.zeros(2), positions=torch.zeros((2, 0)))
    assert outcome.nb_trades.tolist() == [0, 0]


# policies that return a Trade (a gated band, trades.py)


def band_policy(gate_width=None, rho=0.5, half_width=0.1):
    """A band of fixed half-width around inputs row 0 that trades a fraction rho of the way from the edge to its
    centre. With a gate it returns the whole Trade, as BandNetwork does."""

    def policy(inputs, position):
        centre = inputs[:, 0]
        lower, upper = centre - half_width, centre + half_width
        edge = torch.clamp(position, lower, upper)
        trade = band_trade(position, lower, upper, edge + rho * (centre - edge), gate_width)
        return trade if gate_width is not None else trade.position

    return policy


def test_a_gated_band_books_the_same_pnl_costs_and_positions_as_the_hard_one():
    data = random_paths(n=40, n_days=30, seed=11)
    data["inputs"] = -0.4 + 0.05 * data["inputs"]  # a centre near a put's delta, so the band both holds and trades
    hard = hedge(band_policy(), **data, **COSTS)
    gated = hedge(band_policy(gate_width=0.01), **data, **COSTS)
    assert torch.equal(gated.pnl, hard.pnl)
    assert torch.equal(gated.costs, hard.costs)
    assert torch.equal(gated.positions, hard.positions)


def drifting_centre(delta_3):
    """One flat path of 5 days (rate 0, spot at the strike, so no gain and no payoff) whose band centre goes from
    -0.5 to -0.4501 on days 1 and 2, then to `delta_3` on day 3. The put is settled on day 4, so the hedge dates
    are days 0 to 3."""
    centre = torch.tensor([[[-0.5, -0.4501, -0.4501, delta_3, delta_3]]], dtype=torch.float64)
    return {
        "inputs": centre,
        "spot": torch.full((1, 5), STRIKE, dtype=torch.float64),
        "tau": torch.tensor([4]),
        "premium": 0.0,
        "strike": STRIKE,
        "rate": 0.0,
    }


def test_the_gate_lets_a_fee_three_dates_ahead_reach_the_choice_that_risks_it():
    # Day 0 trades from 0 down to the upper edge -0.4, then rho of the way on to -0.5: -0.4 - 0.1 rho = -0.45 at
    # rho = 0.5. It holds on days 1 and 2, near the centre. On day 3 the lower edge is -0.455, 0.005 below the
    # position: no trade, but a larger rho would put the position below the edge and pay a fee. Only the gate
    # sees that.
    eta, fee = 0.01, 0.05
    costs = {"fixed": fee, "kappa": 0.003}

    def slope(gate_width):
        rho = torch.tensor(0.5, dtype=torch.float64, requires_grad=True)
        outcome = hedge(band_policy(gate_width, rho), **drifting_centre(-0.355), **costs)
        assert outcome.nb_trades.item() == 1  # day 0 only, in both cases
        outcome.costs.sum().backward()
        return rho.grad.item()

    # Without the gate the only fee gradient is kappa's, on trades of ~0.45 shares: e^-150, nothing.
    assert slope(None) == pytest.approx(0.0, abs=1e-12)

    # With it, each held day k adds f * sigmoid'(d_k / eta) / eta * dd_k/drho, with dposition/drho = -0.1. On day 3
    # d_3 = lower_3 - position = -0.005, so dd_3/drho = +0.1. On days 1 and 2 the position is nearer the upper
    # edge, d = position - upper = -0.0999 and dd/drho = -0.1. Day 0, 0.4 outside its band, adds ~e^-40. The
    # planned trades of days 1-2 (5e-5 shares) move later positions by ~1e-9 of the slope.
    def sigmoid_slope(d):
        s = 1 / (1 + math.exp(-d / eta))
        return s * (1 - s) / eta

    expected = fee * (0.1 * sigmoid_slope(-0.005) - 2 * 0.1 * sigmoid_slope(-0.0999))
    assert slope(eta) == pytest.approx(expected, rel=1e-6)


def test_a_trade_with_fields_of_the_wrong_shape_raises():
    def policy(inputs, position):
        return Trade(position, position[:1], torch.zeros_like(position))

    with pytest.raises(ValueError, match="Trade's fields"):
        hedge(policy, **random_paths(seed=10))
