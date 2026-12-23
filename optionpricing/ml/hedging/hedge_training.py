"""Train the band network by Deep Hedging: minimize a risk measure of the terminal P&L by backpropagation.

Each step draws a full batch of scenarios from the training bank, hedges them with the network through
`hedge_pnl` and lowers a risk measure of the batch's P&Ls (`risk.py`) by Adam. The gradient flows through every
hedge date of every path, so the objective is the metric the hedger is judged on, with no critic and no reward
shaping (`docs/results/hedging-training.md`, "Deep Hedging instead of SAC").

The objectives:
- `cvar`: the Rockafellar-Uryasev form `cvar_loss(pnl, w, alpha)` with `w` the batch loss's `alpha`-quantile,
  taken afresh at every step. At that `w` the form's slope in `w` is 0, so its gradient is the batch's CVaR
  gradient, and the tail always holds `ceil((1 - alpha) B)` paths. A learned `w` lagged behind a loss falling by
  dollars per epoch, emptied the tail and froze the network (.claude/BUGS.md, B-043).
- `entropic` and `variance`: `RiskMeasure.loss` directly.

The network starts at the best constant band (`init_half_width="tuned"`): a band of the tuned half-width,
tuned on the training bank under the run's costs and risk. The tuned band trades to its edge, so with the
target's start past the edge the start is that band's width, not the best band for the network's own trades.
Started at the delta hedge instead, a fee-trained network first had to widen its band about 30 times, the
violent phase where it froze or overshot. The target's start follows the costs alone: halfway to delta
under a fixed fee (`FEE_INIT_RHO`) and almost at the edge otherwise, where proportional costs leave it.

A spike guard stands between the gradient and Adam: a step whose gradient norm is not finite is skipped, and
from the 20th kept step on the norm is clipped at 10 times the median of the last 50 kept steps with a nonzero
gradient. One spike fills Adam's
second moment and throws the network into heavy trading (.claude/BUGS.md, B-045). Every step uses a full batch,
so no epoch ends on a small, noisy one (B-049). The rate and the gate's width are constant.
The section "Stable training under a fee" of `docs/results/hedging-training.md` explains each choice.

After every epoch the network hedges the validation bank (`hedge_bank`) and is scored by the same risk measure,
computed exactly (`RiskMeasure.loss`: for CVaR, `-cvar(pnl, alpha)`). The best epoch is kept. The untrained
network, the constant band it starts at, is scored first as epoch 0, so training never returns a network that
hedges worse than that band on validation.
"""

import math
import os
import statistics
from collections import deque
from dataclasses import asdict, dataclass, field, fields
from typing import NamedTuple

import torch
from tqdm import tqdm

from optionpricing.hedging.baselines import band_hedge
from optionpricing.hedging.pnl import HedgeSettings
from optionpricing.hedging.risk import RiskMeasure, cvar_loss
from optionpricing.ml.hedging.hedge_dataset import HedgeDataset, hedge_bank, hedge_batch
from optionpricing.ml.hedging.hedge_model import (
    ACTIVATIONS,
    GATE_WIDTH,
    BandNetwork,
    fit_feature_stats,
    network_hedger,
)

# The defaults of `HedgeTrainConfig`. The network size, activation and learning rate are starting points, each to
# be set by a check on the full banks.
DEPTH = 4
WIDTH = 32  # 4 x 32, the network size of Imaki et al.'s band network
ACTIVATION = "silu"  # any key of ACTIVATIONS trains the band
EPOCHS = 50
# ~200 paths in a 95% tail (docs/results/hedging-training.md, "Deep Hedging instead of SAC")
BATCH_SIZE = 4096
# the best of 1e-3, 3e-3 and 1e-2 on the full banks (docs/results/hedging-results.md, "Learning rates")
LR = 1e-2
SEED = 42  # the repo's usual seed
# The target's start under a fixed fee, halfway from the edge to delta. Under a fee, starts from 0.1 to 0.85 all end
# with a median ρ between 0.33 and 0.73 and the same tail (docs/results/hedging-training.md, "Round 5"). Without a
# fee the start is the network's default, ρ = 0.006: at 1% and 0.1% alone the learned ρ is 0.007 to 0.011 at
# η = 0.3 ("Round 4").
FEE_INIT_RHO = 0.5
# The narrowest starting half-width, in shares: softplus(-5), the delta hedge to within 0.0067 shares. A tuned
# width of 0 (no cost) starts here, since softplus never reaches 0.
MIN_HALF_WIDTH = math.log1p(math.exp(-5.0))

# The spike guard. The thresholds are generous on purpose: they only need to catch a spike, which is 1,000 to
# 1e16 times the usual norm (docs/results/hedging-training.md, "Stable training under a fee").
GUARD_WINDOW = 50  # kept steps the median is taken over, about 4 epochs of the full banks
GUARD_WARMUP = 20  # kept steps before clipping starts, so the median is not that of a handful of steps
# The clip, in medians. An epoch's largest step reached 4.6 times the epoch's mean norm in the confirmation runs
# (same doc, "The confirmation runs"), so a clip at 5 caught ordinary steps. 10 leaves them room, sits 100 times
# below the smallest spike, and a step at the cap barely moves Adam's second moment (about 10%).
GUARD_FACTOR = 10.0

# Half-widths above this would overflow `expm1` when mapped to the network's logit, in shares. A band this wide
# never trades at all, so no real start comes near it.
MAX_HALF_WIDTH = 700.0


def spike_cap(recent_norms) -> float | None:
    """The norm a step's gradient is clipped to, given the norms of the last kept steps: `GUARD_FACTOR` times
    their median once there are `GUARD_WARMUP` of them, else None (no clip yet).

    Args:
        recent_norms: the gradient norms of the last kept steps with a nonzero gradient, at most `GUARD_WINDOW` of
            them, all finite and positive. A zero norm is left out: with half the window at 0, the cap would be 0
            and every later step clipped to nothing (.claude/BUGS.md, B-051).
    """
    if len(recent_norms) < GUARD_WARMUP:
        return None
    return GUARD_FACTOR * statistics.median(recent_norms)


def tuned_half_width(dataset: HedgeDataset, hedging: HedgeSettings, risk: RiskMeasure, batch_size: int) -> float:
    """The half-width of the best constant band (`band_hedge`, trading to its edge) on `dataset`, at `hedging` and
    by `risk`, over the test's grid of widths. At least `MIN_HALF_WIDTH`.

    Args:
        dataset: the bank tuned on, the training bank, so the validation bank stays out of training.
        hedging: how the hedges are booked.
        risk: the measure the band is tuned by.
        batch_size: scenarios hedged at a time. It only affects speed and memory.
    """
    # imported here: hedge_evaluation imports this module for its defaults
    from optionpricing.ml.hedging.hedge_evaluation import BAND_WIDTHS, EvalConfig, tune_baseline

    config = EvalConfig(hedging=hedging, risk=risk, batch_size=batch_size)
    best, _ = tune_baseline(band_hedge, BAND_WIDTHS, dataset, config)
    return max(best, MIN_HALF_WIDTH)


@dataclass(frozen=True)
class HedgeTrainConfig:
    """Everything a training run depends on: a run is reproduced from its config and its two banks.

    Network: `depth`, `width` and `activation` (`BandNetwork`'s arguments).
    `init_half_width`: the band's half-width on both sides at the start, in shares, or `"tuned"` for the best
    constant band on the training bank (`tuned_half_width`). That band trades to its edge, so with a target that
    starts past the edge it is a good start, not the best one.
    The target's `ρ` starts from the costs, with no setting: `FEE_INIT_RHO` for every input under a fixed
    fee, else the network's default, 0.006.
    Gate: `gate_width`, the `η` of `band_trade`, in shares.
    `hedging`: how the training hedges are booked (`HedgeSettings`), the same type the test's `EvalConfig` holds.
    `risk`: the objective (`RiskMeasure`), which is also the validation score.
    Optimization: `epochs` (full passes over the training bank), `batch_size` (scenarios per step; CVaR is a
    property of the batch's tail, so batches are large) and `lr` (Adam's rate, constant).
    `seed`: seeds the weights' initialization and the batch order.

    Raises:
        ValueError: for an unknown activation, a non-positive size, count or learning rate, an `init_half_width`
            that is neither `"tuned"` nor a number in (0, `MAX_HALF_WIDTH`] (a bool is not a number here), or
            a `gate_width` that is not positive and finite. `HedgeSettings` and `RiskMeasure` check their own
            fields.
    """

    depth: int = DEPTH
    width: int = WIDTH
    activation: str = ACTIVATION
    init_half_width: float | str = "tuned"
    gate_width: float = GATE_WIDTH
    hedging: HedgeSettings = field(default_factory=HedgeSettings)
    risk: RiskMeasure = field(default_factory=RiskMeasure)
    epochs: int = EPOCHS
    batch_size: int = BATCH_SIZE
    lr: float = LR
    seed: int = SEED

    def __post_init__(self):
        if self.activation not in ACTIVATIONS:
            raise ValueError(f"activation must be one of {tuple(ACTIVATIONS)}, got {self.activation!r}")
        for name in ("depth", "width", "epochs", "batch_size"):
            if getattr(self, name) < 1:
                raise ValueError(f"{name} must be >= 1, got {getattr(self, name)}")
        if not (self.lr > 0 and math.isfinite(self.lr)):
            raise ValueError(f"lr must be positive and finite, got {self.lr}")
        width = self.init_half_width
        # a bool is an int to Python, so True would silently start at a 1-share band (.claude/BUGS.md, B-052)
        is_number = isinstance(width, (int, float)) and not isinstance(width, bool)
        if width != "tuned" and not (is_number and 0 < width <= MAX_HALF_WIDTH):
            raise ValueError(f"init_half_width must be 'tuned' or in (0, {MAX_HALF_WIDTH}] shares, got {width!r}")
        # None, the hard decision, is refused: the network always trains through the gate
        if self.gate_width is None or not (self.gate_width > 0 and math.isfinite(self.gate_width)):
            raise ValueError(f"gate_width must be positive and finite, got {self.gate_width}")

    @classmethod
    def from_dict(cls, values: dict) -> "HedgeTrainConfig":
        """Rebuild a config from `dataclasses.asdict(config)`, as a checkpoint stores it.

        Only the current fields load, in the config and in its `hedging` and `risk`. A config with a field missing
        or a setting since removed was saved by an older version, and is refused rather than filled in with today's
        defaults, which may not be what it trained with.

        Raises:
            ValueError: for a missing field or one since removed, and as `HedgeTrainConfig`, `HedgeSettings` and
                `RiskMeasure` for an invalid value.
        """
        _check_fields(cls, values, "config")
        _check_fields(HedgeSettings, values["hedging"], "config's hedging")
        _check_fields(RiskMeasure, values["risk"], "config's risk")
        return cls(**{**values, "hedging": HedgeSettings(**values["hedging"]), "risk": RiskMeasure(**values["risk"])})


def _check_fields(kind: type, values: dict, label: str) -> None:
    """Refuse `values` unless its keys are exactly the fields of the dataclass `kind`: another set of keys was
    saved by an older version.

    Raises:
        ValueError: naming the missing and the removed keys, with `label` for what `values` is.
    """
    names = {f.name for f in fields(kind)}
    missing, removed = sorted(names - set(values)), sorted(set(values) - names)
    if missing or removed:
        raise ValueError(
            f"the {label} was saved by an older version (missing {missing}, removed {removed}): its training is "
            "reproduced only by the code of its time (git history)"
        )


class TrainReport(NamedTuple):
    """What `train_hedging_model` returns.

    Attributes:
        model: the best network on validation, on the CPU.
        history: one dict per epoch, epoch 0 being the untrained network: `epoch`, `train_loss` (the mean
            training objective of the epoch's steps, NaN at epoch 0), `valid_score` (the validation risk, lower
            is better), `valid_mean_pnl`, `valid_mean_costs`, `w` (the CVaR threshold of the epoch's last step,
            NaN for the other objectives and at epoch 0), `grad_norm_mean` and `grad_norm_max` (the network's
            gradient norm over the epoch's kept steps, before clipping; NaN at epoch 0 and in an epoch without a
            kept step), and the guard's counts: `zero_grad_steps` (steps whose gradient was exactly 0),
            `skipped_steps` (steps skipped for a non-finite gradient), `clipped_steps` (steps clipped by the
            spike guard) and `tail_never_hedged` (the share of the CVaR tail's paths that never held a share,
            over the epoch's steps; NaN without CVaR). The counts are 0 at epoch 0.
        best_epoch: the epoch whose network is returned, 0 if training never beat the untrained network.
        init_half_width: the half-width the network started at, in shares, tuned or from the config.
    """

    model: BandNetwork
    history: list[dict]
    best_epoch: int
    init_half_width: float


@torch.no_grad()
def _validate(model: BandNetwork, dataset: HedgeDataset, config: HedgeTrainConfig) -> dict[str, float]:
    """Score `model` on every scenario of `dataset`: `{"score": the exact risk, "mean_pnl", "mean_costs"}`."""
    outcome = hedge_bank(network_hedger(model), dataset, config.hedging, config.batch_size)
    return {
        "score": float(config.risk.loss(outcome.pnl)),
        "mean_pnl": float(outcome.pnl.mean()),
        "mean_costs": float(outcome.costs.mean()),
    }


def train_hedging_model(
    train_path: str | os.PathLike,
    valid_path: str | os.PathLike,
    config: HedgeTrainConfig = HedgeTrainConfig(),  # noqa: B008 (frozen dataclass, immutable)
    checkpoint_path: str | os.PathLike | None = None,
) -> TrainReport:
    """Train a band network on a training bank, keeping the epoch that scores best on a validation bank.

    The banks come from `generate_hedge_dataset` with the same settings and distinct seeds (`check_compatible`).
    The network standardizes its inputs with the training bank's statistics and starts as a constant band of
    `config.init_half_width`. An epoch is `len(train) // batch_size` full batches (one batch of the whole bank
    if it is smaller), in an order reshuffled every epoch. A step whose batch has no hedge date (every scenario
    exercised at once) has no gradient and is passed over.

    Args:
        train_path: the training bank.
        valid_path: the validation bank.
        config: the run's settings.
        checkpoint_path: where to save the best network (`BandNetwork.save`, with the config as `asdict` and the
            training bank's settings as extras), each time it improves. None saves nothing. The config is rebuilt
            with `HedgeTrainConfig.from_dict`.

    Returns:
        The `TrainReport`.

    Raises:
        ValueError: if a bank is not a hedge bank, the banks do not belong together, or the validation score is
            never finite.
    """
    train_data = HedgeDataset(train_path)
    valid_data = HedgeDataset(valid_path, reference=train_data.settings)
    mean, std = fit_feature_stats(train_data, config.batch_size)
    half_width = config.init_half_width
    if half_width == "tuned":
        half_width = tuned_half_width(train_data, config.hedging, config.risk, config.batch_size)
    # None is the network's default, 0.006: the start of rho follows the costs alone, as the fee runs end at about
    # the same rho from any start (docs/results/hedging-training.md, "Round 5")
    init_rho = FEE_INIT_RHO if config.hedging.fixed > 0 else None
    torch.manual_seed(config.seed)  # the weights' initialization
    model = BandNetwork(
        mean,
        std,
        config.depth,
        config.width,
        math.log(math.expm1(half_width)),  # softplus of the logit is the half-width
        config.activation,
        init_rho,
        config.gate_width,
    )
    batch_order = torch.Generator().manual_seed(config.seed)
    hedger = network_hedger(model)
    cvar_objective = config.risk.name == "cvar"
    optimizer = torch.optim.Adam(model.parameters(), lr=config.lr)
    params = list(model.parameters())
    recent_norms = deque(maxlen=GUARD_WINDOW)

    def save():
        if checkpoint_path is not None:
            model.save(checkpoint_path, config=asdict(config), bank_settings=train_data.settings)

    def record(epoch, train_loss, w=math.nan, norms=(), counts=None, tail_never_hedged=math.nan):
        metrics = _validate(model, valid_data, config)
        counts = counts or {"zero_grad_steps": 0, "skipped_steps": 0, "clipped_steps": 0}
        history.append(
            {
                "epoch": epoch,
                "train_loss": train_loss,
                **{f"valid_{k}": v for k, v in metrics.items()},
                "w": w,
                "grad_norm_mean": sum(norms) / len(norms) if norms else math.nan,
                "grad_norm_max": max(norms) if norms else math.nan,
                **counts,
                "tail_never_hedged": tail_never_hedged,
            }
        )
        return metrics["score"]

    history = []
    best_score = record(0, math.nan)
    best_epoch, best_state = 0, {k: v.clone() for k, v in model.state_dict().items()}
    if math.isfinite(best_score):
        save()
    else:
        best_score = math.inf  # any finite epoch replaces the non-finite start
    # full batches only: the remainder would be a small, noisy last step (.claude/BUGS.md, B-049)
    steps_per_epoch = max(len(train_data) // config.batch_size, 1)
    bar = tqdm(range(1, config.epochs + 1), desc="Training hedger", unit="epoch")
    for epoch in bar:
        model.train()
        order = torch.randperm(len(train_data), generator=batch_order)
        total, steps, norms, w = 0.0, 0, [], math.nan
        counts = {"zero_grad_steps": 0, "skipped_steps": 0, "clipped_steps": 0}
        tail_paths, tail_flat = 0, 0
        for step in range(steps_per_epoch):
            idx = order[step * config.batch_size : (step + 1) * config.batch_size]
            outcome = hedge_batch(hedger, train_data, idx, config.hedging)
            pnl = outcome.pnl
            if not pnl.requires_grad:  # no hedge date in this batch: the network played no part
                continue
            if cvar_objective:
                with torch.no_grad():
                    threshold = torch.quantile(-pnl.detach().to(torch.float64), config.risk.alpha).to(pnl.dtype)
                    tail = -pnl.detach() > threshold
                    tail_paths += int(tail.sum())
                    tail_flat += int((tail & (outcome.positions.detach() == 0).all(dim=1)).sum())
                loss, w = cvar_loss(pnl, threshold, config.risk.alpha), float(threshold)
            else:
                loss = config.risk.loss(pnl)
            optimizer.zero_grad()
            loss.backward()
            norm = float(torch.nn.utils.get_total_norm([p.grad for p in params if p.grad is not None]))
            if not math.isfinite(norm):
                counts["skipped_steps"] += 1
                continue
            counts["zero_grad_steps"] += norm == 0
            cap = spike_cap(recent_norms)
            if cap is not None and norm > cap:
                torch.nn.utils.clip_grads_with_norm_(params, cap, torch.tensor(norm))
                counts["clipped_steps"] += 1
            if norm > 0:  # a zero would pull the median, and so the cap, toward 0 (.claude/BUGS.md, B-051)
                recent_norms.append(norm)
            optimizer.step()
            total, steps = total + float(loss.detach()), steps + 1
            norms.append(norm)
        model.eval()
        never = tail_flat / tail_paths if tail_paths else math.nan
        score = record(epoch, total / steps if steps else math.nan, w, norms, counts, never)
        if score < best_score:
            best_score, best_epoch = score, epoch
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
            save()
        postfix = {"train": f"{history[-1]['train_loss']:.4f}", "valid": f"{score:.4f}", "best": f"{best_epoch}"}
        if counts["zero_grad_steps"]:
            postfix["warning"] = f"{counts['zero_grad_steps']} zero-gradient steps"
        bar.set_postfix(postfix)

    if not math.isfinite(best_score):
        raise ValueError("the validation score was never finite: training diverged (try a lower lr)")
    model.load_state_dict(best_state)
    return TrainReport(model, history, best_epoch, half_width)
