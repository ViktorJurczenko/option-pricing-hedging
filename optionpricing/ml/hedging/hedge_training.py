"""Train the band network by Deep Hedging: minimize a risk measure of the terminal P&L by backpropagation.

Each step draws a batch of scenarios from the training bank, hedges them with the network through `hedge_pnl`
and lowers a risk measure of the batch's P&Ls (`risk.py`) by Adam. The gradient flows through every hedge date
of every path, so the objective is the metric the hedger is judged on, with no critic and no reward shaping
(`docs/results/hedging-training.md`, "Deep Hedging instead of SAC").

The objectives:
- `cvar`: the Rockafellar-Uryasev form `cvar_loss(pnl, w, alpha)`, minimized over the network and the threshold
  `w` together. `w` has its own learning rate, so an experiment can check that it needs one.
- `entropic` and `variance`: `RiskMeasure.loss` directly.

Each rate can decay by a cosine over the run (`cosine_decay`), and the network's gradient norm can be clipped.
With a `gate_width`, the band's trade decision is straight-through (`trades.band_trade`), so a fee saved on a
later date reaches the network's earlier choices (BUGS.md B-046). Its width can decay by a cosine too.
At a constant rate, fee-trained networks collapse a few epochs after the CVaR threshold reaches its level
(BUGS.md B-045). A decaying rate keeps `w` fast early, so it does not freeze (B-043), and both slow late.

After every epoch the network hedges the validation bank (`hedge_bank`) and is scored by the same risk measure,
computed exactly (`RiskMeasure.loss`: for CVaR, `-cvar(pnl, alpha)`, not the training form with the current `w`). The best epoch is kept. The untrained
network, the delta hedge to within its initial band, is scored first as epoch 0, so training never returns a
network that hedges worse than delta on validation.
"""

import math
import os
from dataclasses import asdict, dataclass, field
from typing import NamedTuple

import torch
from tqdm import tqdm

from optionpricing.hedging.pnl import HedgeSettings
from optionpricing.hedging.risk import RiskMeasure, cvar_loss
from optionpricing.ml.hedging.hedge_dataset import HedgeDataset, hedge_bank, hedge_batch
from optionpricing.ml.hedging.hedge_model import (
    ACTIVATIONS,
    RHO_MAX,
    BandNetwork,
    fit_feature_stats,
    network_hedger,
)

# The defaults of `HedgeTrainConfig`. The network size, activation and learning rates are starting points, each to
# be set by a check on the full banks.
DEPTH = 4
WIDTH = 32  # 4 x 32, the network size of Imaki et al.'s band network
INIT_LOGIT = -5.0  # untrained half-width softplus(-5) = 0.0067 shares
ACTIVATION = "silu"  # any key of ACTIVATIONS trains the band
EPOCHS = 50
# ~200 paths in a 95% tail (docs/results/hedging-training.md, "Deep Hedging instead of SAC")
BATCH_SIZE = 4096
# the best of 1e-3, 3e-3 and 1e-2 on the full banks (docs/results/hedging-results.md, "Learning rates")
LR = 1e-2
# w lives in dollars and must track the batch's VaR as the policy changes. Rates up to 30x faster scored the same
# at a 1% cost (docs/results/hedging-results.md, "Learning rates").
W_LR = 1e-2
SEED = 42  # the repo's usual seed


def cosine_decay(step: int, total_steps: int, final_fraction: float) -> float:
    """The factor a learning rate is multiplied by at `step`: a cosine from 1 at step 0 to `final_fraction` at the
    last step, `total_steps - 1`.

    `final_fraction` = 1 keeps the rate constant. A run of one step uses the full rate.

    Args:
        step: the step, from 0 to `total_steps - 1`.
        total_steps: the run's number of steps, >= 1.
        final_fraction: the last step's factor, in (0, 1].

    Raises:
        ValueError: if `total_steps` < 1 or `step` is outside `[0, total_steps)`.
    """
    if total_steps < 1 or not 0 <= step < total_steps:
        raise ValueError(f"step must be in [0, total_steps) with total_steps >= 1, got {step} and {total_steps}")
    progress = step / max(total_steps - 1, 1)
    return final_fraction + (1 - final_fraction) * 0.5 * (1 + math.cos(math.pi * progress))


@dataclass(frozen=True)
class HedgeTrainConfig:
    """Everything a training run depends on: a run is reproduced from its config and its two banks.

    Network: `depth`, `width`, `init_logit`, `activation`, `learn_target`, `rho_max`, `init_rho` (`BandNetwork`'s
    arguments) and `boundary_input` (the distance to the exercise boundary as an 8th input).
    Gate: `gate_width`, the `η` of `band_trade` at the first step, None for the hard decision. `gate_decay` is
    the fraction of it left at the last step, reached by a cosine like the rates.
    `hedging`: how the training hedges are booked (`HedgeSettings`), the same type the test's `EvalConfig` holds.
    `risk`: the objective (`RiskMeasure`), which is also the validation score.
    Optimization: `epochs` (full passes over the training bank), `batch_size` (scenarios per step; CVaR is a
    property of the batch's tail, so batches are large), `lr` (the network's Adam rate) and `w_lr` (the CVaR
    threshold's). `lr_decay` and `w_lr_decay` are the fractions of each rate left at the last step, reached by a
    cosine (`cosine_decay`). 1 keeps a rate constant. `grad_clip` caps the norm of the network's gradient at
    each step (not `w`'s). None does not clip.
    `seed`: seeds the weights' initialization and the batch order.

    Raises:
        ValueError: for an unknown activation, a non-positive size, count or learning rate, a decay outside
            (0, 1], a `grad_clip` or `gate_width` that is not positive and finite, or `rho_max`, `init_rho`
            out of range. `HedgeSettings` and `RiskMeasure` check their own fields.
    """

    depth: int = DEPTH
    width: int = WIDTH
    init_logit: float = INIT_LOGIT
    activation: str = ACTIVATION
    learn_target: bool = False
    rho_max: float = RHO_MAX
    init_rho: float | None = None
    boundary_input: bool = False
    gate_width: float | None = None
    gate_decay: float = 1.0
    hedging: HedgeSettings = field(default_factory=HedgeSettings)
    risk: RiskMeasure = field(default_factory=RiskMeasure)
    epochs: int = EPOCHS
    batch_size: int = BATCH_SIZE
    lr: float = LR
    w_lr: float = W_LR
    lr_decay: float = 1.0
    w_lr_decay: float = 1.0
    grad_clip: float | None = None
    seed: int = SEED

    def __post_init__(self):
        if self.activation not in ACTIVATIONS:
            raise ValueError(f"activation must be one of {tuple(ACTIVATIONS)}, got {self.activation!r}")
        for name in ("depth", "width", "epochs", "batch_size"):
            if getattr(self, name) < 1:
                raise ValueError(f"{name} must be >= 1, got {getattr(self, name)}")
        for name in ("lr", "w_lr"):
            value = getattr(self, name)
            if not (value > 0 and math.isfinite(value)):
                raise ValueError(f"{name} must be positive and finite, got {value}")
        for name in ("lr_decay", "w_lr_decay", "gate_decay"):
            value = getattr(self, name)
            if not 0 < value <= 1:
                raise ValueError(f"{name} must be in (0, 1], got {value}")
        for name in ("grad_clip", "gate_width"):
            value = getattr(self, name)
            if value is not None and not (value > 0 and math.isfinite(value)):
                raise ValueError(f"{name} must be None or positive and finite, got {value}")
        if not 0 < self.rho_max <= 1:
            raise ValueError(f"rho_max must be in (0, 1], got {self.rho_max}")
        if self.init_rho is not None and not 0 < self.init_rho < self.rho_max:
            raise ValueError(f"init_rho must be None or in (0, rho_max = {self.rho_max}), got {self.init_rho}")

    @classmethod
    def from_dict(cls, values: dict) -> "HedgeTrainConfig":
        """Rebuild a config from `dataclasses.asdict(config)`, as a checkpoint stores it."""
        return cls(**{**values, "hedging": HedgeSettings(**values["hedging"]), "risk": RiskMeasure(**values["risk"])})


class TrainReport(NamedTuple):
    """What `train_hedging_model` returns.

    Attributes:
        model: the best network on validation, on the CPU.
        history: one dict per epoch, epoch 0 being the untrained network: `epoch`, `train_loss` (the mean
            training objective of the epoch's steps, NaN at epoch 0), `valid_score` (the validation risk, lower
            is better), `valid_mean_pnl`, `valid_mean_costs`, `w` (the CVaR threshold, NaN for the other
            objectives), `lr` and `w_lr` (the rates of the epoch's last step, `w_lr` NaN without CVaR), and
            `grad_norm_mean` and `grad_norm_max` (the network's gradient norm over the epoch's steps, before
            clipping), and `gate_width` (the gate's width at the epoch's end, NaN without a gate). The rates and
            norms are NaN at epoch 0, and the norms in an epoch without a step.
        best_epoch: the epoch whose network is returned, 0 if training never beat the untrained network.
    """

    model: BandNetwork
    history: list[dict]
    best_epoch: int


@torch.no_grad()
def _validate(model: BandNetwork, dataset: HedgeDataset, config: HedgeTrainConfig) -> dict[str, float]:
    """Score `model` on every scenario of `dataset`: `{"score": the exact risk, "mean_pnl", "mean_costs"}`."""
    outcome = hedge_bank(network_hedger(model, config.boundary_input), dataset, config.hedging, config.batch_size)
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
    The network standardizes its inputs with the training bank's statistics. For CVaR, `w` starts at the VaR of
    the untrained network's loss on the first batch, so it begins near its optimum. A step whose batch has no
    hedge date (every scenario exercised at once) has no gradient and is skipped.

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
    mean, std = fit_feature_stats(train_data, config.boundary_input, config.batch_size)
    torch.manual_seed(config.seed)  # the weights' initialization
    model = BandNetwork(
        mean,
        std,
        config.depth,
        config.width,
        config.init_logit,
        config.activation,
        config.learn_target,
        config.rho_max,
        config.init_rho,
        config.gate_width,
    )
    batch_order = torch.Generator().manual_seed(config.seed)
    hedger = network_hedger(model, config.boundary_input)

    w = None
    groups = [{"params": model.parameters(), "lr": config.lr}]
    if config.risk.name == "cvar":
        first = torch.randperm(len(train_data), generator=torch.Generator().manual_seed(config.seed))
        with torch.no_grad():
            loss = -hedge_batch(hedger, train_data, first[: config.batch_size], config.hedging).pnl
        w = torch.nn.Parameter(torch.quantile(loss.to(torch.float64), config.risk.alpha).to(loss.dtype))
        groups.append({"params": [w], "lr": config.w_lr})
    optimizer = torch.optim.Adam(groups)

    def save():
        if checkpoint_path is not None:
            model.save(checkpoint_path, config=asdict(config), bank_settings=train_data.settings)

    def record(epoch, train_loss, rates=(math.nan, math.nan), norms=()):
        metrics = _validate(model, valid_data, config)
        history.append(
            {
                "epoch": epoch,
                "train_loss": train_loss,
                **{f"valid_{k}": v for k, v in metrics.items()},
                "w": math.nan if w is None else float(w.detach()),
                "lr": rates[0],
                "w_lr": rates[1],
                "grad_norm_mean": sum(norms) / len(norms) if norms else math.nan,
                "grad_norm_max": max(norms) if norms else math.nan,
                "gate_width": math.nan if model.gate_width is None else model.gate_width,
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
    steps_per_epoch = math.ceil(len(train_data) / config.batch_size)
    total_steps = config.epochs * steps_per_epoch
    params = list(model.parameters())
    bar = tqdm(range(1, config.epochs + 1), desc="Training hedger", unit="epoch")
    for epoch in bar:
        model.train()
        order = torch.randperm(len(train_data), generator=batch_order)
        total, steps, norms, rates = 0.0, 0, [], (math.nan, math.nan)
        for step in range(steps_per_epoch):
            idx = order[step * config.batch_size : (step + 1) * config.batch_size]
            # the schedules count every step of the run, skipped ones too, so they end at their final fraction
            at = (epoch - 1) * steps_per_epoch + step
            if config.gate_width is not None:
                model.gate_width = config.gate_width * cosine_decay(at, total_steps, config.gate_decay)
            pnl = hedge_batch(hedger, train_data, idx, config.hedging).pnl
            loss = cvar_loss(pnl, w, config.risk.alpha) if w is not None else config.risk.loss(pnl)
            if not pnl.requires_grad:  # no hedge date in this batch: the network played no part
                continue
            optimizer.param_groups[0]["lr"] = config.lr * cosine_decay(at, total_steps, config.lr_decay)
            if w is not None:
                optimizer.param_groups[1]["lr"] = config.w_lr * cosine_decay(at, total_steps, config.w_lr_decay)
            optimizer.zero_grad()
            loss.backward()
            grads = [p.grad for p in params if p.grad is not None]
            norm = torch.nn.utils.get_total_norm(grads)
            if config.grad_clip is not None:
                torch.nn.utils.clip_grads_with_norm_(params, config.grad_clip, norm)
            optimizer.step()
            total, steps = total + float(loss.detach()), steps + 1
            norms.append(float(norm))
            rates = tuple(g["lr"] for g in optimizer.param_groups) + (math.nan,) * (w is None)
        model.eval()
        score = record(epoch, total / steps if steps else math.nan, rates, norms)
        if score < best_score:
            best_score, best_epoch = score, epoch
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
            save()
        bar.set_postfix(train=f"{history[-1]['train_loss']:.4f}", valid=f"{score:.4f}", best=f"{best_epoch}")

    if not math.isfinite(best_score):
        raise ValueError("the validation score was never finite: training diverged (try a lower lr)")
    model.load_state_dict(best_state)
    return TrainReport(model, history, best_epoch)
