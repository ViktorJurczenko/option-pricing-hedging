"""Tests for `band_trade`, the one rule by which a no-trade band holds or trades."""

import math

import pytest
import torch

from optionpricing.hedging.trades import Trade, band_trade

LOWER, UPPER = -0.45, -0.33  # a band around delta -0.40


def band(n):
    return torch.full((n,), LOWER, dtype=torch.float64), torch.full((n,), UPPER, dtype=torch.float64)


def test_inside_the_band_the_position_is_held_bit_for_bit_and_no_trade_is_made():
    # on an edge counts as inside, so a position the band just moved to is not traded again
    position = torch.tensor([-0.41, LOWER, UPPER, -0.3300000001], dtype=torch.float64)
    trade = band_trade(position, *band(4))
    assert torch.equal(trade.position, position)
    assert torch.equal(trade.indicator, torch.zeros(4, dtype=torch.float64))


def test_outside_the_band_the_default_target_is_the_edge_crossed():
    position = torch.tensor([-0.9, 0.2], dtype=torch.float64)
    trade = band_trade(position, *band(2))
    assert trade.position.tolist() == [LOWER, UPPER]
    assert trade.indicator.tolist() == [1.0, 1.0]
    assert torch.equal(trade.planned, trade.position - position)  # the trade made is the one planned


def test_outside_the_band_a_given_target_is_reached_exactly():
    position = torch.tensor([-0.9, 0.2, -0.40], dtype=torch.float64)
    target = torch.full((3,), -0.4123456789, dtype=torch.float64)
    trade = band_trade(position, *band(3), target)
    # where, not held + (target - held): the latter can round away from the target
    assert trade.position[:2].tolist() == [-0.4123456789, -0.4123456789]
    assert trade.position[2] == position[2]  # inside: held, whatever the target
    assert trade.planned[2] == pytest.approx(-0.0123456789)  # planned is still the would-be trade inside


def test_a_zero_width_band_trades_any_position_off_its_centre():
    position = torch.tensor([-0.4, -0.4 + 1e-12], dtype=torch.float64)
    centre = torch.full((2,), -0.4, dtype=torch.float64)
    trade = band_trade(position, centre, centre)
    assert trade.indicator.tolist() == [0.0, 1.0]
    assert torch.equal(trade.position, centre)


def test_an_empty_batch_gives_empty_fields():
    trade = band_trade(torch.zeros(0, dtype=torch.float64), *band(0))
    assert all(field.shape == (0,) for field in trade)


def test_the_gate_changes_no_forward_value():
    gen = torch.Generator().manual_seed(0)
    position = torch.empty(200, dtype=torch.float64).uniform_(-1, 0.2, generator=gen)  # inside and outside
    target = torch.empty(200, dtype=torch.float64).uniform_(LOWER, UPPER, generator=gen)
    hard = band_trade(position, *band(200), target)
    gated = band_trade(position, *band(200), target, gate_width=0.01)
    for name in Trade._fields:
        assert torch.equal(getattr(hard, name), getattr(gated, name)), name


def test_without_a_gate_the_decision_has_no_gradient():
    position = torch.tensor([-0.9, -0.4], dtype=torch.float64, requires_grad=True)
    assert not band_trade(position, *band(2)).indicator.requires_grad


@pytest.mark.parametrize(("position", "distance_slope"), [(-0.47, -1.0), (-0.31, 1.0), (-0.44, -1.0)])
def test_the_gate_slope_is_the_sigmoid_slope_of_the_distance_outside(position, distance_slope):
    # d = max(lower - p, p - upper), so dd/dp is -1 nearer the lower edge and +1 nearer the upper one. The
    # indicator's slope is sigmoid'(d / eta) / eta * dd/dp, on either side of the edge (-0.44 is inside).
    eta = 0.01
    held = torch.tensor([position], dtype=torch.float64, requires_grad=True)
    lower, upper = band(1)
    band_trade(held, lower, upper, gate_width=eta).indicator.sum().backward()
    d = max(LOWER - position, position - UPPER)
    s = 1 / (1 + math.exp(-d / eta))
    assert held.grad.item() == pytest.approx(s * (1 - s) / eta * distance_slope, rel=1e-12)


def test_a_wider_band_lowers_the_gated_chance_of_a_trade_even_when_no_trade_is_made():
    # The point of the gate: an edge moved away from a held position gets a gradient that says "fewer trades".
    lower = torch.tensor([LOWER], dtype=torch.float64, requires_grad=True)
    upper = torch.tensor([UPPER], dtype=torch.float64)
    trade = band_trade(torch.tensor([-0.44], dtype=torch.float64), lower, upper, gate_width=0.01)
    trade.indicator.sum().backward()
    assert trade.indicator.item() == 0
    assert lower.grad.item() > 0  # lowering the lower edge (a wider band) lowers the indicator


def test_the_gated_position_moves_by_the_planned_trade_times_the_gate_slope():
    # position = held + g (target - held): on a holding day its slope in the target is g's forward value, 0, but
    # its slope in the distance carries the planned trade.
    eta, target = 0.01, torch.tensor([-0.40], dtype=torch.float64, requires_grad=True)
    lower = torch.tensor([LOWER], dtype=torch.float64, requires_grad=True)
    held = torch.tensor([-0.44], dtype=torch.float64)
    band_trade(held, lower, torch.tensor([UPPER], dtype=torch.float64), target, eta).position.sum().backward()
    d = LOWER + 0.44
    s = 1 / (1 + math.exp(-d / eta))
    assert target.grad.item() == 0
    assert lower.grad.item() == pytest.approx(s * (1 - s) / eta * (-0.40 + 0.44), rel=1e-12)


@pytest.mark.parametrize(
    ("delta", "start"),
    [
        (UPPER, UPPER - 0.02),  # delta on the upper edge: the planned trade points to the nearest edge (B-048)
        (-0.39, UPPER - 0.001),  # delta away from the nearest edge: the planned trade points back inside
    ],
)
def test_a_held_position_passes_its_gradient_on_unchanged_through_the_gate(delta, start):
    # B-048: with the gate's slope in the held position, each held date multiplied the gradient by
    # 1 + planned sigmoid'(d/eta)/eta * dd/dheld: 1.1 in the first case, 0.26 in the second. Over 300 dates
    # the gradient grew to 1e13 or vanished to 1e-174. The position's gate now reads the held position as a
    # constant: each held date's factor is exactly 1, whatever the target.
    eta, rho = 0.01, 0.5
    held = torch.tensor([start], dtype=torch.float64, requires_grad=True)
    lower, upper = band(1)
    position = held
    for _ in range(300):
        target = position + rho * (delta - position)  # a fraction rho of the way to delta, inside the band
        trade = band_trade(position, lower, upper, target, eta)
        assert trade.indicator.item() == 0  # held every date
        position = trade.position
    position.sum().backward()
    assert held.grad.item() == 1.0


def test_the_cost_keeps_the_gates_slope_in_the_held_position():
    # The path by which a fee saved later reaches earlier choices: the indicator still moves with the held
    # position, and the position still moves with the band's edges.
    eta = 0.01
    held = torch.tensor([UPPER - 0.005], dtype=torch.float64, requires_grad=True)
    upper = torch.tensor([UPPER], dtype=torch.float64, requires_grad=True)
    trade = band_trade(held, band(1)[0], upper, torch.tensor([-0.40], dtype=torch.float64), eta)
    (trade.indicator + trade.position).sum().backward()
    s = 1 / (1 + math.exp(0.005 / eta))
    slope = s * (1 - s) / eta
    assert held.grad.item() == pytest.approx(1 + slope, rel=1e-12)  # held passes 1, the indicator adds its slope
    # d = held - upper: the indicator's slope is -slope, the position's -slope * planned
    assert upper.grad.item() == pytest.approx(-slope - slope * (-0.40 - held.item()), rel=1e-12)


@pytest.mark.parametrize("gate_width", [0.0, -0.01, math.inf, math.nan])
def test_an_invalid_gate_width_is_refused(gate_width):
    with pytest.raises(ValueError, match="gate_width"):
        band_trade(torch.zeros(1), *band(1), gate_width=gate_width)
