"""Terminal P&L of a hedged short American put, the one place the hedging accounting lives.

The hedger sells the put for `p_0` at `t_0`, trades shares on its hedge dates and settles at the exercise day
`τ`. Everything is booked in dollars of `t_0`, discounted by the bank account `e^{r t}`, so cash earning `r`
drops out of the formula. With `S̃_t = e^{-r t} S_t`, a self-financing hedge ends with

    P&L = p_0 + Σ_j δ_j (S̃_{t_{j+1}} - S̃_{t_j}) - Σ_j e^{-r t_j} c_j - e^{-r τ} Z_τ

where `δ_j` is the position chosen at hedge date `t_j` (it earns from `t_j` on), `c_j` the cost of the trade
`δ_j - δ_{j-1}` (with `δ_{-1} = 0`), and `Z_τ` the settlement cost (payoff plus closing trade, `settlement.py`).
The last position earns until `τ`, so on a grid coarser than daily the last interval is cut short at `τ`.

Training, evaluation and every baseline call `hedge_pnl`, so the accounting exists once.

A policy is any callable `policy(inputs, position) -> new_position`. `inputs` is the
`(nb_scenarios, nb_features)` slice of the caller's features at the hedge date, and `position` the
`(nb_scenarios,)` shares held before the trade. What the features are is the caller's choice. This function
only slices them, so a network, a delta hedge and no hedge all fit. A policy may also return a `trades.Trade`,
whose indicator then carries the cost's gradient (`trades.py`).

A settlement is any callable `settlement(spot, position, strike, proportional, fixed, kappa) -> Z`, such as
`cash_settlement` and `physical_settlement`. `Z` has one value per scenario, shape `(nb_scenarios,)`. It is also
called without the last three, to get the payoff before costs, so they must default to no cost.
"""

import numbers
from collections.abc import Callable
from dataclasses import dataclass

import torch

from optionpricing.hedging.costs import KAPPA, transaction_cost
from optionpricing.hedging.settlement import cash_settlement
from optionpricing.hedging.simulator import DAYS_PER_YEAR
from optionpricing.hedging.trades import Trade

Policy = Callable[[torch.Tensor, torch.Tensor], torch.Tensor | Trade]
Settlement = Callable[..., torch.Tensor]


@dataclass(frozen=True)
class HedgeSettings:
    """How a hedge is booked: when it is rebalanced, how the put is settled and what trades cost.

    Training and testing each hold one, so a policy can be tested at other settings than it was trained at, as
    `dataclasses.replace(settings, proportional=0.001)`.

    Attributes:
        rebalance_every (int): days between hedge dates, >= 1 (a numpy integer works too). 1 is daily.
        settlement (Settlement): what ending the put costs the hedger, a function as in the module docstring. It is
            `cash_settlement` or `physical_settlement` (`settlement.py`), or one of the caller's.
        proportional (float): cost rate on the dollars traded, >= 0.
        fixed (float): fee per trade, in dollars, >= 0.
        kappa (float | None): width in shares of the fee's straight-through gradient, > 0 (`costs.py`). It changes
            no P&L, only the gradient, and only where no gate carries it: for the band network, the closing trade.
            None is accepted without a fee, where it has no effect.

    Raises:
        ValueError: for a settlement that is not callable, `rebalance_every` not an integer >= 1, a negative or
            non-finite cost, an invalid `kappa`, or `fixed > 0` with `kappa` None.
    """

    rebalance_every: int = 1  # daily, the project's default (docs/results/hedging-training.md, "The defaults")
    settlement: Settlement = cash_settlement
    proportional: float = 0.0
    fixed: float = 0.0
    kappa: float | None = KAPPA

    def __post_init__(self):
        if not callable(self.settlement):
            raise ValueError(f"settlement must be a function such as cash_settlement, got {self.settlement!r}")
        days = self.rebalance_every
        # bool is an Integral too, but True as a number of days is a mistake
        if isinstance(days, bool) or not isinstance(days, numbers.Integral) or days < 1:
            raise ValueError(f"rebalance_every must be an integer >= 1, got {days!r}")
        # transaction_cost checks the rates and kappa; a zero trade exercises the checks without a gradient
        transaction_cost(0.0, 1.0, *self.cost_args)
        if self.fixed > 0 and self.kappa is None:
            raise ValueError("kappa is needed when fixed > 0: it shapes the fee's gradient")

    @property
    def cost_args(self) -> tuple[float, float, float | None]:
        """`(proportional, fixed, kappa)`, the cost arguments of `transaction_cost` and the settlements, in order."""
        return self.proportional, self.fixed, self.kappa


@dataclass(frozen=True)
class HedgeOutcome:
    """What one batch of hedged scenarios ended with, all in dollars of `t_0`.

    Attributes:
        pnl: terminal P&L of each scenario, shape `(nb_scenarios,)`, differentiable in the policy's parameters.
        costs: discounted transaction costs of each scenario, trades and the settlement's closing trade, shape
            `(nb_scenarios,)`.
        positions: shares held after each hedge date, shape `(nb_scenarios, n_dates)`. A scenario keeps its last
            position after its `τ`, so its final column is the position settled.
    """

    pnl: torch.Tensor
    costs: torch.Tensor
    positions: torch.Tensor

    @property
    def nb_trades(self) -> torch.Tensor:
        """Number of hedge dates on which each scenario's position changed, shape `(nb_scenarios,)`, int64.

        Positions start at 0 before the first date and repeat after `τ`, so a change between columns is a trade.
        The settlement's closing trade is not counted. A band that holds its position trades on fewer dates than
        the delta hedge, which is what a fixed fee charges for.
        """
        held = torch.nn.functional.pad(self.positions, (1, 0))
        return (held.diff(dim=1) != 0).sum(dim=1)


def _as_float(x, dtype=None) -> torch.Tensor:
    """Return `x` as a floating tensor (float64 unless a dtype is given), keeping a tensor's graph."""
    x = x if isinstance(x, torch.Tensor) else torch.as_tensor(x, dtype=dtype or torch.float64)
    if not x.is_floating_point():
        x = x.to(dtype or torch.float64)
    return x if dtype is None else x.to(dtype)


def _check_scenarios(inputs, spot, tau, premium, strike, rate) -> tuple[torch.Tensor, ...]:
    """The scenarios of `hedge_pnl` as tensors of `spot`'s dtype, scalars spread to one value per scenario, or
    ValueError where a shape or `tau` is wrong. Same order as the arguments."""
    spot = _as_float(spot)
    if spot.ndim != 2 or spot.shape[0] == 0:
        raise ValueError(f"spot must have shape (nb_scenarios, n_days) with nb_scenarios >= 1, got {tuple(spot.shape)}")
    nb_scenarios, n_days = spot.shape
    inputs = _as_float(inputs, spot.dtype)
    if inputs.ndim != 3 or inputs.shape[0] != nb_scenarios or inputs.shape[2] != n_days:
        raise ValueError(
            f"inputs must have shape ({nb_scenarios}, nb_features, {n_days}) to match spot, got {tuple(inputs.shape)}"
        )
    tau = torch.as_tensor(tau, device=spot.device)
    if tau.is_floating_point() or tau.shape != (nb_scenarios,):
        raise ValueError(f"tau must be an int tensor of shape ({nb_scenarios},), got {tau.dtype} {tuple(tau.shape)}")
    if not torch.all((tau >= 0) & (tau < n_days)):
        raise ValueError(f"tau must be in [0, {n_days - 1}], the days of spot")
    per_scenario = []
    for name, value in (("premium", premium), ("strike", strike), ("rate", rate)):
        value = torch.as_tensor(value, dtype=spot.dtype, device=spot.device)
        if value.shape not in ((), (nb_scenarios,)):
            raise ValueError(f"{name} must be a scalar or of shape ({nb_scenarios},), got {tuple(value.shape)}")
        per_scenario.append(value.expand(nb_scenarios))
    return inputs, spot, tau.long(), *per_scenario


def _rebalance(
    policy: Policy,
    inputs: torch.Tensor,
    position: torch.Tensor,
    alive: torch.Tensor,
    spot: torch.Tensor,
    settings: HedgeSettings,
) -> tuple[torch.Tensor, torch.Tensor]:
    """One hedge date: ask the policy for its position and price the trade, for the scenarios still `alive`.

    An ended scenario keeps its position and pays nothing. Its features are zeros for the policy, since past expiry
    they are NaN, and a NaN fed to the network makes its gradients NaN even where the output is discarded.

    Returns:
        `(new position, undiscounted cost)`, each of shape `(nb_scenarios,)`.
    """
    zero = torch.zeros((), dtype=position.dtype, device=position.device)
    proposed = policy(torch.where(alive[:, None], inputs, zero), position)
    trade = proposed if isinstance(proposed, Trade) else None
    if trade is not None:
        proposed = trade.position
    if not isinstance(proposed, torch.Tensor) or proposed.shape != position.shape:
        got = tuple(proposed.shape) if isinstance(proposed, torch.Tensor) else type(proposed).__name__
        raise ValueError(f"policy must return a tensor of shape ({len(position)},), got {got}")
    new = torch.where(alive, proposed.to(position.dtype), position)
    if trade is None:
        return new, transaction_cost(new - position, spot, *settings.cost_args)
    if trade.planned.shape != position.shape or trade.indicator.shape != position.shape:
        raise ValueError(f"a Trade's fields must all have shape ({len(position)},)")
    made = torch.where(alive, trade.indicator.to(position.dtype), zero)
    return new, transaction_cost(trade.planned.to(position.dtype), spot, *settings.cost_args, made)


def _settle(
    settlement: Settlement, spot: torch.Tensor, position: torch.Tensor, strike: torch.Tensor, *cost_args
) -> torch.Tensor:
    """What `settlement` charges each scenario, shape `(nb_scenarios,)`.

    The shape is checked because any other one would broadcast: a single number would be charged to every scenario
    with no error.
    """
    settled = settlement(spot, position, strike, *cost_args)
    if not isinstance(settled, torch.Tensor) or settled.shape != position.shape:
        got = tuple(settled.shape) if isinstance(settled, torch.Tensor) else type(settled).__name__
        raise ValueError(f"settlement must return a tensor of shape ({len(position)},), got {got}")
    return settled


def hedge_pnl(
    policy: Policy,
    inputs,
    spot,
    tau,
    premium,
    strike,
    rate,
    settings: HedgeSettings = HedgeSettings(),  # noqa: B008 (frozen dataclass, immutable)
) -> HedgeOutcome:
    """Hedge a batch of short puts with `policy` and book each scenario's terminal P&L, discounted to `t_0`.

    Days are on the scenario bank's daily grid (day `d` is `d / DAYS_PER_YEAR` years). The hedge dates are days
    `0, m, 2m, ...` before `τ`, with `m = settings.rebalance_every`. The policy is called once per hedge date on
    every scenario, in order, so a position can depend on the one before it. A scenario whose `τ` has passed keeps
    its position and trades nothing. A NaN at or before `τ` makes the P&L NaN, a later one is never read.

    Args:
        policy (Policy): `policy(inputs, position) -> position`, see the module docstring. It returns a tensor of
            shape `(nb_scenarios,)`, or a `Trade` of such tensors, whose indicator then gives the cost's gradient.
            The P&L is the same either way.
        inputs: the policy's features, shape `(nb_scenarios, nb_features, n_days)`, time last as `spot`. Built
            by the caller.
        spot: share prices, shape `(nb_scenarios, n_days)`, positive up to each scenario's `τ`. Later days may
            be NaN.
        tau: exercise or expiry day of each scenario, ints in `[0, n_days - 1]`, shape `(nb_scenarios,)`. At
            `τ = 0` the put is settled at once, with no hedge.
        premium: price received for each put at `t_0`, in dollars, shape `(nb_scenarios,)` or a scalar.
        strike: strike, a scalar or shape `(nb_scenarios,)`, > 0.
        rate: risk-free rate of each scenario, a scalar or shape `(nb_scenarios,)`.
        settings (HedgeSettings): rebalancing, settlement and costs. The costs are charged on every trade and on
            the settlement's closing trade.

    Returns:
        HedgeOutcome: the batch's P&L, costs and positions.

    Raises:
        ValueError: if a shape does not match, `tau` is out of range, the policy or the settlement returns the
            wrong shape, or `strike` or a settlement price is not positive.
    """
    inputs, spot, tau, premium, strike, rate = _check_scenarios(inputs, spot, tau, premium, strike, rate)
    nb_scenarios, n_days = spot.shape

    # Every day past τ reads day τ, so a scenario is frozen at its τ: an interval past τ earns nothing and the
    # NaNs after expiry are never read. The discount is frozen too, or a held position would earn its drift.
    days = torch.arange(n_days, device=spot.device)
    discount = torch.exp(-rate[:, None] * days / DAYS_PER_YEAR)  # e^{-r t_d}, (nb_scenarios, n_days)
    until_tau = torch.minimum(days, tau[:, None])
    frozen = torch.gather(spot, 1, until_tau)
    spot_disc = torch.gather(discount, 1, until_tau) * frozen

    # The hedge dates, in order
    position = torch.zeros(nb_scenarios, dtype=spot.dtype, device=spot.device)  # δ_{-1} = 0: no shares before day 0
    gains, costs = torch.zeros_like(position), torch.zeros_like(position)
    positions = []
    for d in range(0, int(tau.max()), settings.rebalance_every):
        position, cost = _rebalance(policy, inputs[:, :, d], position, d < tau, frozen[:, d], settings)
        costs = costs + discount[:, d] * cost
        # The position chosen on day d earns from d to the next hedge date, or to τ if that comes first.
        nxt = min(d + settings.rebalance_every, n_days - 1)
        gains = gains + position * (spot_disc[:, nxt] - spot_disc[:, d])
        positions.append(position)

    # Settlement at τ: the payoff owed to the holder plus the cost of closing the share position. The shares'
    # value is already in `gains`, so closing them changes the P&L only by that trade's cost.
    rows = torch.arange(nb_scenarios, device=spot.device)  # with `tau`, picks each scenario's own day τ
    spot_tau, discount_tau = frozen[rows, tau], discount[rows, tau]
    settled = _settle(settings.settlement, spot_tau, position, strike, *settings.cost_args)
    # The same settlement without costs, to split the costs out
    payoff = _settle(settings.settlement, spot_tau, position, strike)
    pnl = premium + gains - costs - discount_tau * settled
    costs = costs + discount_tau * (settled - payoff)  # add the closing trade's cost to the reported costs
    stacked = torch.stack(positions, dim=1) if positions else spot.new_zeros((nb_scenarios, 0))
    return HedgeOutcome(pnl=pnl, costs=costs, positions=stacked)
