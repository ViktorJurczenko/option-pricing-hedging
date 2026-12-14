"""How a no-trade band trades: the one place the decision "trade or hold" and the trade it makes are computed.

A band `[lower, upper]` around delta holds the position while it is inside and otherwise trades it to a target:
the nearest edge, delta, or a point between them. The network and the band baselines all trade through
`band_trade`, so the rule exists once, as the P&L does in `pnl.py`.

The decision to trade is a step, `1[d > 0]` with `d = max(lower - position, position - upper)` the signed
distance outside the band (> 0 outside, <= 0 inside). A step has no gradient, so a choice whose payoff is a
trade avoided later (a fee not paid three dates on) is invisible to backpropagation (.claude/BUGS.md, B-046).
With a `gate_width` `η`, the decision is straight-through, as the fixed fee in `costs.py`: the forward pass
keeps the exact step, and the backward pass uses the slope of `sigmoid(d / η)`. The gate then reads as the
probability of trading, and the new position and the cost are those of "trade with that probability":

    position = held + g (target - held),   cost = g (ε |target - held| S + f)

Forward both are exactly the hard rule's. Backward, a fee saved later reaches every earlier choice through the
positions held in between, since a held position passes its gradient on unchanged.

In the position, the gate's slope reads the held position as a constant: it reaches the band's edges and the
target, not the position the band was given. With the full slope, a held date multiplies the gradient on the
position by `1 + planned σ'(d/η) / η · ∂d/∂held`. That factor exceeds 1 whenever the planned trade points to the
nearest edge, for example toward delta when delta sits on an edge, and it compounds over hundreds of held dates:
gradient norms of 1e4 to 1e17 that froze or collapsed fee training (.claude/BUGS.md, B-048). Without that term
a held date passes the gradient on with a factor of exactly 1. The cost keeps the full slope, held position
included: a fee is charged once per date, so that slope adds to the gradient instead of multiplying it, and it
is the path by which a fee saved later reaches the earlier choices.
"""

import math
from typing import NamedTuple

import torch


class Trade(NamedTuple):
    """What a band does at one hedge date, for a batch of scenarios. Each field has shape `(nb_scenarios,)`.

    A policy may return a `Trade` instead of a bare position. `hedge_pnl` then charges the trade's cost as
    `indicator * cost(planned)`, so the gate's gradient reaches the cost too.

    Attributes:
        position: shares held after the date, exactly the held position where no trade is made.
        planned: the trade made if the band trades, `target - held`, in shares. It is not 0 inside the band:
            there `indicator` is 0 and no trade is made.
        indicator: 1 where a trade is made, else 0, exact in the forward pass. With a gate width its gradient
            is the slope of `sigmoid(d / η)`, else it has none.
    """

    position: torch.Tensor
    planned: torch.Tensor
    indicator: torch.Tensor


def band_trade(
    position: torch.Tensor,
    lower: torch.Tensor,
    upper: torch.Tensor,
    target: torch.Tensor | None = None,
    gate_width: float | None = None,
) -> Trade:
    """Hold `position` inside `[lower, upper]`, else trade it to `target` (by default the edge it crossed).

    On an edge the position counts as inside. Inside the band the returned position is exactly the one held, not
    a value close to it, so the P&L sees a zero trade and charges no cost.

    Args:
        position: shares held before the trade.
        lower, upper: the band's edges, in shares, `lower <= upper`, broadcastable with `position`.
        target: where a position outside the band is moved to, broadcastable with `position`. None trades to
            the nearest edge, `clamp(position, lower, upper)`.
        gate_width: `η`, the width in shares of the gate's smooth slope, positive and finite. None keeps the
            hard decision with no gradient.

    Returns:
        The `Trade`.

    Raises:
        ValueError: if `gate_width` is not None and not positive and finite.
    """
    if gate_width is not None and not (gate_width > 0 and math.isfinite(gate_width)):
        raise ValueError(f"gate_width must be None or positive and finite, got {gate_width}")
    if target is None:
        target = torch.clamp(position, lower, upper)
    distance = torch.maximum(lower - position, position - upper)  # > 0 outside the band
    hard = distance > 0
    # Where hard is 1 the planned trade is never 0: a target inside the band or on its edge is at least `distance`
    # away from a position outside it. So a fee charged through the indicator always pays for a real trade.
    planned = target - position
    # where, not position + hard * planned: held + (target - held) can round away from target
    new = torch.where(hard, target, position)
    indicator = hard.to(position.dtype)
    if gate_width is None:
        return Trade(new, planned, indicator)
    # Forward: soft - soft.detach() is exactly 0, so the position and the indicator are exact. Backward: the
    # gate's slope, times the planned trade for the position.
    soft = torch.sigmoid(distance / gate_width)
    nudge = soft - soft.detach()
    # the position's gate holds the held position constant, so a held date's factor is exactly 1 (see the module)
    held = position.detach()
    soft_held = torch.sigmoid(torch.maximum(lower - held, held - upper) / gate_width)
    return Trade(new + (soft_held - soft_held.detach()) * planned, planned, indicator + nudge)
