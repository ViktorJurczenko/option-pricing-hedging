"""The Deep Hedging policy: a no-transaction band network around the surrogate delta (Imaki et al. 2021).

At each hedge date `k` the network reads the day's features and the position held, and outputs three numbers
`a_k, b_k, c_k`. The first two are a band around the surrogate delta `Δ_k`, the third says how far a trade goes:

    lower edge   Δ_k - softplus(a_k)
    upper edge   Δ_k + softplus(b_k)
    target       e_k + ρ_k (Δ_k - e_k),   with e_k the edge crossed and ρ_k = RHO_MAX sigmoid(c_k)

A position inside the band is held exactly, so it pays no cost. One outside is moved to the target. `ρ` = 0 trades to
the edge, the better target under proportional costs, and `ρ` near 1 trades to delta, the better one under a fixed fee
(.claude/BUGS.md, B-044). The trade goes through `trades.band_trade`, the rule the band baselines use too, with its
straight-through gate of width `gate_width`, so a fee saved on a later date reaches `ρ` and the edges
(.claude/BUGS.md, B-046). The gate changes gradients only, never a position.

**The position held is read without a gradient.** With one, every date would multiply the gradient on the held
position by how the band's edges react to it, and over hundreds of dates that product overflows (.claude/BUGS.md,
B-050). Without it, the new position depends on the held one with a slope of exactly 1 on a held date and 0 on a
trade. The training gradient is then a truncated one, and the forward pass is exact.

The network is a `pnl.Policy`, called on one hedge date of `hedge_inputs`. It standardizes its features itself, with
the training bank's statistics stored as buffers, so a saved network reads raw features on any bank.
"""

import math
import os
from collections.abc import Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

from optionpricing.hedging.trades import Trade, band_trade
from optionpricing.ml.hedging.hedge_dataset import HedgeDataset, Hedger
from optionpricing.ml.surrogate.tree.tree_model import ACTIVATIONS

# The rows of the `inputs` tensor the network reads, in this order. Units:
# - log_moneyness: ln(S_k / K).
# - time_left: time to expiry `T - t_k`, in years.
# - sigma, rate: the contract's volatility and risk-free rate, per year.
# - delta: the surrogate's dV/dS of the put, in shares (in [-1, 0]). The band is centred on it.
# - gamma: the surrogate's d2V/dS2 of the put, in shares per dollar.
# The distance to the exercise boundary is left out: it is a function of the others and adds at most a cent of CVaR
# (docs/results/hedging-results.md, "The boundary input adds at most a cent").
FEATURES = ("log_moneyness", "time_left", "sigma", "rate", "delta", "gamma")
DELTA = FEATURES.index("delta")
# Tag of the files `BandNetwork.save` writes, so `load` refuses anything else.
FORMAT = "hedge_policy"
# The largest fraction of the way from the band's edge to delta a trade can go. The target moves by 1 - ρ times the
# edge's move, so the cap keeps at least a tenth of that gradient for the edges.
RHO_MAX = 0.9
# Initial bias of the target logit: ρ = 0.9 sigmoid(-5) = 0.006, so the untrained network trades to the edge
# like the plain band.
TARGET_LOGIT = -5.0
# The gate's width `η`, in shares. Under the fee, 0.3 trained at CVaR 95% has the best mean P&L of the widths and
# CVaR levels tried, for a CVaR 95% within 6 cents of the best (docs/results/hedging-training.md, "Round 6").
GATE_WIDTH = 0.3


def hedge_inputs(batch: dict[str, torch.Tensor], strike: float) -> torch.Tensor:
    """Stack a batch of scenarios into the `inputs` tensor `hedge_pnl` slices for the network.

    Args:
        batch: a batch of `HedgeDataset` items (indexed with a tensor or list), holding `spot`, `delta`,
            `gamma` and `time_left` of shape `(nb_scenarios, n_days)` and `sigma`, `rate` of shape
            `(nb_scenarios,)`.
        strike: the bank's strike, in dollars, > 0.

    Returns:
        A tensor of shape `(nb_scenarios, len(FEATURES), n_days)`, in the batch's dtype.
        Days from a scenario's `τ` on may be NaN: `hedge_pnl` never shows them to the policy.

    Raises:
        ValueError: if `strike` is not positive and finite, or `spot` is not 2-D.
    """
    if not (strike > 0 and math.isfinite(strike)):
        raise ValueError(f"strike must be positive and finite, got {strike}")
    spot = batch["spot"]
    if spot.ndim != 2:
        raise ValueError(f"spot must have shape (nb_scenarios, n_days), got {tuple(spot.shape)}")
    rows = [
        torch.log(spot / strike),
        batch["time_left"],
        batch["sigma"][:, None].expand(spot.shape),
        batch["rate"][:, None].expand(spot.shape),
        batch["delta"],
        batch["gamma"],
    ]
    return torch.stack(rows, dim=1)


def fit_feature_stats(dataset: HedgeDataset, chunk_size: int = 4096) -> tuple[torch.Tensor, torch.Tensor]:
    """Mean and standard deviation of each feature over the hedge dates of a bank, to standardize the inputs.

    Only days before each scenario's `τ` count, the days the policy is called on. The bank is read in chunks of
    scenarios, so a large bank never needs all its features in memory at once. A feature constant over the bank
    (e.g. one volatility for every contract) gets a standard deviation of 1, so standardizing only centres it.

    Args:
        dataset: a `HedgeDataset`, the training bank.
        chunk_size: scenarios read at a time, >= 1.

    Returns:
        `(mean, std)`, float64 tensors of shape `(n_features,)`.

    Raises:
        ValueError: if `chunk_size` < 1 or the bank has no hedge date (every `τ` is 0).
    """
    if chunk_size < 1:
        raise ValueError(f"chunk_size must be >= 1, got {chunk_size}")
    n_features = len(FEATURES)
    total = torch.zeros(n_features, dtype=torch.float64)
    total_sq = torch.zeros(n_features, dtype=torch.float64)
    count = 0
    for start in range(0, len(dataset), chunk_size):
        batch = dataset[torch.arange(start, min(start + chunk_size, len(dataset)))]
        inputs = hedge_inputs(batch, dataset.strike).to(torch.float64)
        hedge_day = torch.arange(inputs.shape[2]) < batch["tau"][:, None]  # (nb_scenarios, n_days)
        values = inputs.permute(0, 2, 1)[hedge_day]  # (n_hedge_dates, n_features)
        total += values.sum(dim=0)
        total_sq += (values**2).sum(dim=0)
        count += len(values)
    if count == 0:
        raise ValueError("the bank has no hedge date (every scenario is exercised at once): nothing to fit")
    mean = total / count
    # E[x^2] - E[x]^2 can round below 0 for a constant feature
    std = (total_sq / count - mean**2).clamp_min(0).sqrt()
    std = torch.where(std > 1e-12 * mean.abs().clamp_min(1.0), std, torch.ones_like(std))
    return mean, std


class BandNetwork(nn.Module):
    """No-transaction band network: features and position held in, new position out (a `pnl.Policy`).

    `depth` hidden layers of `width` units, each followed by `activation`, then a linear layer to the band's two
    logits and the target logit. The input is the standardized features plus the position
    held, which matters under costs: the best trade depends on where the hedge already is.

    Args:
        mean, std: the features' statistics (`fit_feature_stats`), shape `(len(FEATURES),)`.
        depth: number of hidden layers, >= 1.
        width: units per hidden layer, >= 1.
        activation: a key of `ACTIVATIONS`. Nothing differentiates the band with respect to the inputs (unlike
            the surrogate, whose Greeks are autograd derivatives), so any of them can train it. SiLU gives a
            smooth band, ReLU a piecewise-linear one.
        init_logit: bias of both band logits at initialization, finite. The untrained half-widths are
            `softplus(init_logit)` shares, 0.0067 at the default -5: the delta hedge to within a few thousandths
            of a share. More negative is closer to delta, but Adam moves the bias by about one learning rate per
            step, so the band would take longer to open.
        init_rho: `ρ` for every input at the start, in (0, `RHO_MAX`). None starts its logit at
            `TARGET_LOGIT`, `ρ` = 0.006, which trades almost to the edge.
        gate_width: `η` of `band_trade`, the width in shares of the trade decision's straight-through slope,
            positive and finite. It only changes gradients, never a position. It is a training setting, so `save`
            does not keep it: a loaded network has `GATE_WIDTH`.

    Raises:
        ValueError: if `mean` and `std` are not both of shape `(len(FEATURES),)`, a std is not positive,
            `depth` or `width` < 1, `activation` is unknown, `init_logit` is not finite, `init_rho` is outside
            (0, `RHO_MAX`), or `gate_width` is invalid.
    """

    def __init__(
        self,
        mean: Sequence[float] | torch.Tensor,
        std: Sequence[float] | torch.Tensor,
        depth: int = 4,
        width: int = 32,
        init_logit: float = -5.0,
        activation: str = "silu",
        init_rho: float | None = None,
        gate_width: float = GATE_WIDTH,
    ):
        super().__init__()
        mean = torch.as_tensor(mean, dtype=torch.float32)
        std = torch.as_tensor(std, dtype=torch.float32)
        if mean.shape != (len(FEATURES),) or std.shape != mean.shape:
            raise ValueError(
                f"mean and std must have shape ({len(FEATURES)},), one entry per feature, got {tuple(mean.shape)} "
                f"and {tuple(std.shape)}"
            )
        if not torch.all(std > 0):
            raise ValueError("every std must be > 0")
        if min(depth, width) < 1:
            raise ValueError(f"depth and width must be >= 1, got {depth} and {width}")
        if not math.isfinite(init_logit):
            raise ValueError(f"init_logit must be finite, got {init_logit}")
        if activation not in ACTIVATIONS:
            raise ValueError(f"activation must be one of {tuple(ACTIVATIONS)}, got {activation!r}")
        if init_rho is not None and not 0 < init_rho < RHO_MAX:
            raise ValueError(f"init_rho must be None or in (0, RHO_MAX = {RHO_MAX}), got {init_rho}")
        # None is `band_trade`'s hard decision, which the network never trains through
        if gate_width is None or not (gate_width > 0 and math.isfinite(gate_width)):
            raise ValueError(f"gate_width must be positive and finite, got {gate_width}")
        self.hparams = {
            "depth": depth,
            "width": width,
            "init_logit": init_logit,
            "activation": activation,
            "init_rho": init_rho,
        }
        self.gate_width = gate_width
        self.register_buffer("mean", mean)
        self.register_buffer("std", std)
        layers = []
        n_in = len(mean) + 1  # the features plus the position held
        for _ in range(depth):
            layers += [nn.Linear(n_in, width), ACTIVATIONS[activation]()]
            n_in = width
        out = nn.Linear(n_in, 3)
        with torch.no_grad():
            out.weight.zero_()  # the same band and target for every input at the start
            out.bias[:2].fill_(init_logit)
            fraction = None if init_rho is None else init_rho / RHO_MAX
            out.bias[2] = TARGET_LOGIT if fraction is None else math.log(fraction / (1 - fraction))
        self.net = nn.Sequential(*layers, out)

    def _outputs(self, inputs: torch.Tensor, position: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """`(lower, upper, ρ)` for one hedge date. See `band`."""
        if inputs.ndim != 2 or inputs.shape[1] != len(FEATURES) or position.shape != inputs.shape[:1]:
            raise ValueError(
                f"inputs must have shape (nb_scenarios, {len(FEATURES)}) and position (nb_scenarios,), got "
                f"{tuple(inputs.shape)} and {tuple(position.shape)}"
            )
        dtype = self.mean.dtype
        # the held position is read as a feature, not differentiated through (see the module docstring)
        held = position.detach().to(dtype)[:, None]
        x = torch.cat([(inputs.to(dtype) - self.mean) / self.std, held], dim=1)
        logits = self.net(x).to(inputs.dtype)
        delta = inputs[:, DELTA]
        rho = RHO_MAX * torch.sigmoid(logits[:, 2])
        return delta - F.softplus(logits[:, 0]), delta + F.softplus(logits[:, 1]), rho

    def band(self, inputs: torch.Tensor, position: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """The band's edges `(Δ - l, Δ + u)` for one hedge date, each of shape `(nb_scenarios,)`.

        Args:
            inputs: one hedge date of `hedge_inputs`, shape `(nb_scenarios, n_features)`.
            position: shares held before the trade, shape `(nb_scenarios,)`.
        """
        lower, upper, _ = self._outputs(inputs, position)
        return lower, upper

    def target_fraction(self, inputs: torch.Tensor, position: torch.Tensor) -> torch.Tensor:
        """`ρ`, the fraction of the way from the edge to delta a trade goes, in `[0, RHO_MAX)`. Shape
        `(nb_scenarios,)`. Arguments as `band`."""
        return self._outputs(inputs, position)[2]

    def forward(self, inputs: torch.Tensor, position: torch.Tensor) -> Trade:
        """Hold `position` if it is inside the band, else trade to the edge it crossed, then a fraction `ρ` on to
        delta, through `band_trade`.

        Returns:
            The `Trade`, so `hedge_pnl` charges the cost through the gate. Its `position` is the new position, shape
            `(nb_scenarios,)`.
        """
        lower, upper, rho = self._outputs(inputs, position)
        edge = torch.clamp(position, lower, upper)
        target = edge + rho * (inputs[:, DELTA] - edge)
        return band_trade(position, lower, upper, target, self.gate_width)

    def save(self, path: str | os.PathLike, **extra) -> None:
        """Save the network with everything `load` needs to rebuild it, plus `extra` (e.g. the training config).

        The gate width is not saved: it shapes training gradients only and is not a property of the network. The
        training config in `extra` records it.
        """
        torch.save(
            {
                "format": FORMAT,
                "hparams": self.hparams,
                "n_features": len(FEATURES),
                "state_dict": self.state_dict(),
                "extra": extra,
            },
            path,
        )

    @classmethod
    def load(cls, path: str | os.PathLike) -> tuple["BandNetwork", dict]:
        """Rebuild a network saved by `save`. Returns `(network, extra)`.

        Only the current network loads. A file with another number of features, other settings or other layers was
        saved by an older version, and is refused rather than converted.

        Raises:
            ValueError: if the file was not written by `BandNetwork.save`, or was written by an older version of it.
        """
        checkpoint = torch.load(path, map_location="cpu", weights_only=True)
        if not isinstance(checkpoint, dict) or checkpoint.get("format") != FORMAT:
            raise ValueError(f"'{path}' is not a hedge policy (BandNetwork.save, format '{FORMAT}')")
        older = f"'{path}' was saved by an older version of the network"
        hint = "Score it with the code of its time (git history)."
        n = checkpoint["n_features"]
        if n != len(FEATURES):
            raise ValueError(f"{older}: it reads {n} features, not {len(FEATURES)}. {hint}")
        hparams = checkpoint["hparams"]
        # a missing setting would take today's default without a word, and the activation is not in the weights
        current = set(cls(torch.zeros(n), torch.ones(n)).hparams)
        missing, removed = sorted(current - set(hparams)), sorted(set(hparams) - current)
        if missing or removed:
            raise ValueError(f"{older}: settings missing {missing}, removed {removed}. {hint}")
        model = cls(torch.zeros(n), torch.ones(n), **hparams)
        try:
            model.load_state_dict(checkpoint["state_dict"])
        except RuntimeError as error:  # another layer shape
            raise ValueError(f"{older}: its weights do not fit the network of its settings. {hint}") from error
        return model, checkpoint["extra"]


def network_hedger(model: BandNetwork) -> Hedger:
    """The band network with its own features (`hedge_inputs`), as a `Hedger` for `hedge_batch` and
    `hedge_bank`."""
    return Hedger(model, hedge_inputs)
